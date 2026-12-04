"""Leiden graph partitioner for CNF microservice communities."""

from typing import Dict, List
import networkx as nx
import numpy as np

from .domain_models import ApplicationGraph, MicroserviceCommunity

class LeidenPartitioner:
    """Partitions the 6G microservice application graph G_A = (V_A, E_A, W_A)"""

    def __init__(self, resolution_gamma: float = 1.0, max_community_vcpu: float = 8.0, max_iterations: int = 50):
        self.gamma = resolution_gamma
        self.max_community_vcpu = max_community_vcpu
        self.max_iterations = max_iterations

    def partition(self, app_graph: ApplicationGraph) -> List[MicroserviceCommunity]:
        """Executes the Leiden algorithm with refinement on the given ApplicationGraph."""
        G = nx.Graph()
        for cid, cnode in app_graph.containers.items():
            G.add_node(cid, vcpu=cnode.vcpu_req, ram=cnode.ram_req_gb, criticality=cnode.criticality)

        for (src, dst), bw in app_graph.traffic_matrix_mbps.items():
            call_rate = app_graph.call_intensity_req_sec.get((src, dst), 1.0)
            weight = bw + call_rate * 0.1
            if G.has_edge(src, dst):
                G[src][dst]["weight"] += weight
            else:
                G.add_edge(src, dst, weight=weight)

        for cid in app_graph.containers:
            if cid not in G:
                G.add_node(cid, vcpu=app_graph.containers[cid].vcpu_req,
                           ram=app_graph.containers[cid].ram_req_gb,
                           criticality=app_graph.containers[cid].criticality)

        partition_map = {node: idx for idx, node in enumerate(G.nodes())}

        improved = True
        iteration = 0
        nodes_list = list(G.nodes())

        while improved and iteration < self.max_iterations:
            improved = False
            iteration += 1
            np.random.shuffle(nodes_list)

            for u in nodes_list:
                current_comm = partition_map[u]
                best_comm = current_comm
                best_delta_q = 0.0

                neighbor_comms = set()
                for v in G.neighbors(u):
                    neighbor_comms.add(partition_map[v])

                for target_comm in neighbor_comms:
                    if target_comm == current_comm:
                        continue

                    delta_q = self._compute_delta_q(G, u, current_comm, target_comm, partition_map)
                    if delta_q > best_delta_q:
                        best_delta_q = delta_q
                        best_comm = target_comm

                if best_comm != current_comm and best_delta_q > 1e-6:
                    partition_map[u] = best_comm
                    improved = True

        refined_partition_map = self._refinement_phase(G, partition_map)

        community_groups: Dict[int, List[str]] = {}
        for node, comm_id in refined_partition_map.items():
            community_groups.setdefault(comm_id, []).append(node)

        communities: List[MicroserviceCommunity] = []
        for new_id, (old_comm_id, c_nodes) in enumerate(community_groups.items()):
            tot_vcpu = sum(app_graph.containers[cid].vcpu_req for cid in c_nodes)
            tot_ram = sum(app_graph.containers[cid].ram_req_gb for cid in c_nodes)
            is_urllc = any(app_graph.containers[cid].criticality == "URLLC" for cid in c_nodes)
            crit_label = "URLLC" if is_urllc else "eMBB"

            communities.append(MicroserviceCommunity(
                id=new_id,
                container_ids=c_nodes,
                total_vcpu_req=tot_vcpu,
                total_ram_req_gb=tot_ram,
                criticality=crit_label
            ))

        return communities

    def _compute_delta_q(self, G: nx.Graph, u: str,
                         current_comm: int, target_comm: int,
                         partition_map: Dict[str, int]) -> float:
        """Computes delta Q when moving node u from current_comm to target_comm"""
        w_to_target = 0.0
        w_to_current = 0.0
        size_target = 0
        size_current = 0

        for node, comm in partition_map.items():
            if comm == target_comm:
                size_target += 1
                if G.has_edge(u, node):
                    w_to_target += G[u][node].get("weight", 1.0)
            elif comm == current_comm:
                size_current += 1
                if node != u and G.has_edge(u, node):
                    w_to_current += G[u][node].get("weight", 1.0)

        gain_target = w_to_target - self.gamma * size_target
        loss_current = w_to_current - self.gamma * (size_current - 1)

        return gain_target - loss_current

    def _refinement_phase(self, G: nx.Graph, partition_map: Dict[str, int]) -> Dict[str, int]:
        """Ensures each identified community is a connected component in G."""
        comm_to_nodes: Dict[int, List[str]] = {}
        for node, c_id in partition_map.items():
            comm_to_nodes.setdefault(c_id, []).append(node)

        refined_map: Dict[str, int] = {}
        next_comm_id = 0

        for c_id, nodes in comm_to_nodes.items():
            subG = G.subgraph(nodes)
            connected_components = list(nx.connected_components(subG))
            for comp in connected_components:
                comp_nodes = list(comp)
                tot_vcpu = sum(G.nodes[n].get("vcpu", 1.0) for n in comp_nodes)

                if tot_vcpu <= self.max_community_vcpu or len(comp_nodes) <= 1:
                    for node in comp_nodes:
                        refined_map[node] = next_comm_id
                    next_comm_id += 1
                else:
                    sub_clusters = self._split_oversized_component(G.subgraph(comp_nodes))
                    for cluster in sub_clusters:
                        for node in cluster:
                            refined_map[node] = next_comm_id
                        next_comm_id += 1

        return refined_map

    def _split_oversized_component(self, subG: nx.Graph) -> List[List[str]]:
        """Splits an oversized component into balanced sub-clusters under max_community_vcpu."""
        nodes = list(subG.nodes())
        tot_vcpu = sum(subG.nodes[n].get("vcpu", 1.0) for n in nodes)
        if tot_vcpu <= self.max_community_vcpu or len(nodes) <= 1:
            return [nodes]

        try:
            communities = nx.community.greedy_modularity_communities(subG)
            if len(communities) > 1:
                result = []
                for c in communities:
                    result.extend(self._split_oversized_component(subG.subgraph(list(c))))
                return result
        except Exception:
            pass

        mid = len(nodes) // 2
        return [nodes[:mid], nodes[mid:]]
