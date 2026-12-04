"""Tests for Leiden partitioning and MBB container migration."""

import networkx as nx

from src.orchestrator.domain_models import (
    ApplicationGraph,
    ContainerNode,
    NetworkLink,
    PhysicalNode,
)
from src.orchestrator.leiden_partitioner import LeidenPartitioner
from src.orchestrator.mbb_migration_manager import (
    MakeBeforeBreakMigrationManager,
    MigrationRequest,
)


def _build_sample_cnf_graph() -> ApplicationGraph:
    containers = {
        "vdu_1": ContainerNode("vdu_1", "vDU-1", 2.0, 4.0, 500.0, "URLLC"),
        "vcu_up_1": ContainerNode("vcu_up_1", "vCU-UP-1", 2.0, 4.0, 500.0, "URLLC"),
        "local_upf_1": ContainerNode("local_upf_1", "Local-UPF-1", 2.0, 4.0, 600.0, "URLLC"),
        "v2x_app_1": ContainerNode("v2x_app_1", "V2X-Edge-1", 1.5, 2.0, 400.0, "URLLC"),
        "analytics_1": ContainerNode("analytics_1", "Cloud-Analytics", 4.0, 8.0, 200.0, "eMBB"),
        "billing_1": ContainerNode("billing_1", "Cloud-Billing", 2.0, 4.0, 100.0, "eMBB"),
    }
    traffic = {
        ("vdu_1", "vcu_up_1"): 800.0,
        ("vcu_up_1", "local_upf_1"): 750.0,
        ("local_upf_1", "v2x_app_1"): 650.0,
        ("local_upf_1", "analytics_1"): 15.0,
        ("analytics_1", "billing_1"): 200.0,
    }
    calls = {k: v * 0.5 for k, v in traffic.items()}
    return ApplicationGraph(containers=containers, traffic_matrix_mbps=traffic, call_intensity_req_sec=calls)


def _build_nodes_and_links():
    n1 = PhysicalNode("MEC_Node_01", "Edge 1", "EDGE_MEC", 8.0, 32.0, 1200.0)
    n2 = PhysicalNode("MEC_Node_02", "Edge 2", "EDGE_MEC", 8.0, 32.0, 1200.0)
    link = NetworkLink("MEC_Node_01", "MEC_Node_02", distance_km=1.2, bandwidth_capacity_mbps=10000.0)
    return [n1, n2], {("MEC_Node_01", "MEC_Node_02"): link}


def test_leiden_partitioner_produces_connected_capacity_safe_communities():
    """Verifies all communities respect vCPU bounds and preserve connected subgraph invariant."""
    graph = _build_sample_cnf_graph()
    partitioner = LeidenPartitioner(resolution_gamma=1.0, max_community_vcpu=8.0)
    communities = partitioner.partition(graph)

    assert len(communities) >= 2
    assigned = [cid for c in communities for cid in c.container_ids]
    assert set(assigned) == set(graph.containers.keys())
    assert len(assigned) == len(graph.containers)

    nx_g = nx.Graph()
    for (u, v) in graph.traffic_matrix_mbps:
        nx_g.add_edge(u, v)
    for comm in communities:
        assert comm.total_vcpu_req <= 8.0
        assert nx.is_connected(nx_g.subgraph(comm.container_ids))


def test_network_link_four_layer_latency_model():
    """Verifies 4-layer optical fiber + TSN + IPsec + CNI latency decomposition."""
    link = NetworkLink("MEC_Node_01", "MEC_Node_02", distance_km=2.0, tsn_hops=2)
    t_prop = link.compute_propagation_latency_ms()
    t_total = link.compute_total_link_latency_ms()
    assert 0.009 < t_prop < 0.011
    assert abs(t_total - (t_prop + 0.04 + 0.01 + 0.05)) < 1e-6


def test_mbb_migration_zero_packet_loss_and_downtime_within_sla():
    """Verifies 3GPP SSC Mode 3 Make-Before-Break achieves 0% packet loss and < 30 ms switchover."""
    nodes, links = _build_nodes_and_links()
    mgr = MakeBeforeBreakMigrationManager(physical_nodes=nodes, network_links=links)
    req = MigrationRequest(
        migration_id="mig_test_mbb",
        service_request_id="v2x_urllc_01",
        container_id="local_upf_1",
        source_node_id="MEC_Node_01",
        target_node_id="MEC_Node_02",
        memory_footprint_mb=512.0,
        dirty_page_rate_mbps=40.0,
        packet_arrival_rate_pps=5000.0,
        max_downtime_sla_ms=30.0,
    )
    res = mgr.execute_migration(req, mode="MAKE_BEFORE_BREAK")
    assert res.is_successful is True
    assert res.packet_loss_percentage == 0.0
    assert res.switchover_downtime_ms < 30.0
    assert res.sla_downtime_violated is False


def test_bbm_baseline_incurs_packet_loss_and_higher_downtime():
    """Verifies Break-Before-Make baseline incurs packet loss and exceeds MBB downtime."""
    nodes, links = _build_nodes_and_links()
    mgr = MakeBeforeBreakMigrationManager(physical_nodes=nodes, network_links=links)
    req = MigrationRequest(
        migration_id="mig_test_bbm",
        service_request_id="v2x_urllc_01",
        container_id="local_upf_1",
        source_node_id="MEC_Node_01",
        target_node_id="MEC_Node_02",
        memory_footprint_mb=512.0,
        dirty_page_rate_mbps=40.0,
        packet_arrival_rate_pps=5000.0,
        max_downtime_sla_ms=30.0,
    )
    res_mbb = mgr.execute_migration(req, mode="MAKE_BEFORE_BREAK")
    res_bbm = mgr.execute_migration(req, mode="BREAK_BEFORE_MAKE")
    assert res_bbm.switchover_downtime_ms > res_mbb.switchover_downtime_ms
    assert res_bbm.packet_loss_percentage > 0.0


def test_mbb_missing_node_returns_controlled_failure():
    """Verifies graceful error handling when target MEC node is absent from topology."""
    nodes, links = _build_nodes_and_links()
    mgr = MakeBeforeBreakMigrationManager(physical_nodes=nodes, network_links=links)
    req = MigrationRequest(
        migration_id="mig_invalid",
        service_request_id="v2x_urllc_01",
        container_id="local_upf_1",
        source_node_id="MEC_Node_01",
        target_node_id="MEC_UNKNOWN",
        memory_footprint_mb=256.0,
        dirty_page_rate_mbps=20.0,
        packet_arrival_rate_pps=1000.0,
    )
    res = mgr.execute_migration(req, mode="MAKE_BEFORE_BREAK")
    assert res.is_successful is False
    assert res.packet_loss_percentage == 100.0
