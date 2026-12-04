"""Kubernetes and Multus CNI manifest generator."""

import os
import sys
import json
from dataclasses import dataclass
from typing import (
    Dict,
    List,
    Optional,
    Any,
    Set,
)
import yaml

if sys.platform == "win32":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from .domain_models import (
    ContainerNode,
    ApplicationGraph,
    PhysicalNode,
    MicroserviceCommunity,
    PlacementSolution,
)

@dataclass
class MultusNetworkConfig:
    """Configuration specification for a secondary Multus CNI network interface."""
    network_name: str = "n9-forwarding-net"
    cni_type: str = "macvlan"  # "macvlan", "sriov", "ipvlan", or "bridge"
    master_interface: str = "eth1"
    mode: str = "bridge"
    subnet: str = "192.168.100.0/24"
    gateway: str = "192.168.100.1"
    ipam_type: str = "host-local"

@dataclass
class K8sManifestConfig:
    """Master configuration for Kubernetes manifest generation."""
    namespace: str = "orchestration-6g"
    image_registry: str = "registry.6g-core.local/cnf"
    image_tag: str = "v1.4.0"
    enable_multus_n9: bool = True
    enable_multus_n3: bool = True
    enable_pod_affinity: bool = True
    enable_pod_anti_affinity: bool = True
    enforce_guaranteed_qos: bool = True
    enable_security_hardening: bool = True
    service_account_name: str = "cnf-orchestrator-sa"

@dataclass
class GeneratedManifestBundle:
    """Structured collection of generated Kubernetes manifests."""
    network_attachment_definitions: List[Dict[str, Any]]
    deployments: List[Dict[str, Any]]
    services: List[Dict[str, Any]]
    config_maps: List[Dict[str, Any]]
    raw_yaml: str
    manifest_count: int
    container_count: int
    active_edge_nodes: List[str]

class K8sManifestGenerator:
    """Translates mathematical PlacementSolutions into declarative Kubernetes manifests."""

    def __init__(
        self,
        config: Optional[K8sManifestConfig] = None,
        n9_net_config: Optional[MultusNetworkConfig] = None,
        n3_net_config: Optional[MultusNetworkConfig] = None,
    ):
        self.config = config or K8sManifestConfig()
        self.n9_net_config = n9_net_config or MultusNetworkConfig(
            network_name="n9-forwarding-net",
            cni_type="macvlan",
            master_interface="eth1",
            subnet="192.168.109.0/24",
            gateway="192.168.109.1",
        )
        self.n3_net_config = n3_net_config or MultusNetworkConfig(
            network_name="n3-access-net",
            cni_type="macvlan",
            master_interface="eth2",
            subnet="192.168.103.0/24",
            gateway="192.168.103.1",
        )

    def generate_network_attachment_definitions(self) -> List[Dict[str, Any]]:
        """Generates NetworkAttachmentDefinition CRDs for Multus CNI (k8s.cni.cncf.io/v1)."""
        nads: List[Dict[str, Any]] = []

        if self.config.enable_multus_n9:
            cni_config_n9 = {
                "cniVersion": "0.3.1",
                "type": self.n9_net_config.cni_type,
                "master": self.n9_net_config.master_interface,
                "mode": self.n9_net_config.mode,
                "ipam": {
                    "type": self.n9_net_config.ipam_type,
                    "subnet": self.n9_net_config.subnet,
                    "routes": [{"dst": "192.168.0.0/16"}],
                    "gateway": self.n9_net_config.gateway,
                },
            }
            nads.append({
                "apiVersion": "k8s.cni.cncf.io/v1",
                "kind": "NetworkAttachmentDefinition",
                "metadata": {
                    "name": self.n9_net_config.network_name,
                    "namespace": self.config.namespace,
                    "labels": {
                        "app.kubernetes.io/part-of": "6g-cnf-orchestration",
                        "network.6g.io/interface-type": "3gpp-n9-tunnel",
                    },
                },
                "spec": {
                    "config": json.dumps(cni_config_n9),
                },
            })

        if self.config.enable_multus_n3:
            cni_config_n3 = {
                "cniVersion": "0.3.1",
                "type": self.n3_net_config.cni_type,
                "master": self.n3_net_config.master_interface,
                "mode": self.n3_net_config.mode,
                "ipam": {
                    "type": self.n3_net_config.ipam_type,
                    "subnet": self.n3_net_config.subnet,
                    "routes": [{"dst": "0.0.0.0/0"}],
                    "gateway": self.n3_net_config.gateway,
                },
            }
            nads.append({
                "apiVersion": "k8s.cni.cncf.io/v1",
                "kind": "NetworkAttachmentDefinition",
                "metadata": {
                    "name": self.n3_net_config.network_name,
                    "namespace": self.config.namespace,
                    "labels": {
                        "app.kubernetes.io/part-of": "6g-cnf-orchestration",
                        "network.6g.io/interface-type": "3gpp-n3-access",
                    },
                },
                "spec": {
                    "config": json.dumps(cni_config_n3),
                },
            })

        return nads

    def generate_deployment(
        self,
        container: ContainerNode,
        target_node_id: str,
        community_id: Optional[int] = None,
    ) -> Dict[str, Any]:
        """Generates a Kubernetes Deployment manifest for a specific ContainerNode."""
        sanitized_name = container.id.lower().replace("_", "-")
        app_label = f"cnf-{sanitized_name}"

        cpu_millicores = int(container.vcpu_req * 1000)
        ram_mebibytes = int(container.ram_req_gb * 1024)

        resources: Dict[str, Any] = {
            "requests": {
                "cpu": f"{cpu_millicores}m",
                "memory": f"{ram_mebibytes}Mi",
            },
            "limits": {
                "cpu": f"{cpu_millicores}m",
                "memory": f"{ram_mebibytes}Mi",
            },
        }

        pod_annotations: Dict[str, str] = {
            "prometheus.io/scrape": "true",
            "prometheus.io/port": "9100",
            "prometheus.io/path": "/metrics",
            "cgroups.6g.io/criticality": container.criticality,
        }

        multus_nets: List[Dict[str, str]] = []
        if self.config.enable_multus_n9:
            multus_nets.append({"name": self.n9_net_config.network_name, "interface": "net1"})
        if self.config.enable_multus_n3 and "upf" in container.id.lower():
            multus_nets.append({"name": self.n3_net_config.network_name, "interface": "net2"})

        if multus_nets:
            pod_annotations["k8s.v1.cni.cncf.io/networks"] = json.dumps(multus_nets)

        affinity: Dict[str, Any] = {}

        if self.config.enable_pod_affinity and community_id is not None:
            affinity["podAffinity"] = {
                "preferredDuringSchedulingIgnoredDuringExecution": [
                    {
                        "weight": 100,
                        "podAffinityTerm": {
                            "labelSelector": {
                                "matchExpressions": [
                                    {
                                        "key": "leiden.6g.io/community-id",
                                        "operator": "In",
                                        "values": [str(community_id)],
                                    }
                                ]
                            },
                            "topologyKey": "kubernetes.io/hostname",
                        },
                    }
                ]
            }

        if self.config.enable_pod_anti_affinity:
            affinity["podAntiAffinity"] = {
                "preferredDuringSchedulingIgnoredDuringExecution": [
                    {
                        "weight": 80,
                        "podAffinityTerm": {
                            "labelSelector": {
                                "matchExpressions": [
                                    {
                                        "key": "app.kubernetes.io/name",
                                        "operator": "In",
                                        "values": [app_label],
                                    }
                                ]
                            },
                            "topologyKey": "kubernetes.io/hostname",
                        },
                    }
                ]
            }

        container_security_context: Dict[str, Any] = {
            "allowPrivilegeEscalation": False,
            "readOnlyRootFilesystem": True,
            "runAsNonRoot": True,
            "runAsUser": 10001,
            "capabilities": {
                "drop": ["ALL"],
                "add": ["NET_ADMIN", "NET_RAW"],  # Required for GTP-U raw socket / XDP tunnel offload
            },
        }

        node_selector: Dict[str, str] = {
            "node.6g.io/site-id": target_node_id,
        }

        pod_labels = {
            "app.kubernetes.io/name": app_label,
            "app.kubernetes.io/part-of": "6g-cnf-orchestration",
            "cnf.6g.io/container-id": container.id,
            "cnf.6g.io/criticality": container.criticality,
        }
        if community_id is not None:
            pod_labels["leiden.6g.io/community-id"] = str(community_id)

        deployment = {
            "apiVersion": "apps/v1",
            "kind": "Deployment",
            "metadata": {
                "name": f"deployment-{sanitized_name}",
                "namespace": self.config.namespace,
                "labels": pod_labels,
            },
            "spec": {
                "replicas": 1,
                "selector": {
                    "matchLabels": {
                        "app.kubernetes.io/name": app_label,
                    },
                },
                "template": {
                    "metadata": {
                        "labels": pod_labels,
                        "annotations": pod_annotations,
                    },
                    "spec": {
                        "serviceAccountName": self.config.service_account_name,
                        "nodeSelector": node_selector,
                        "affinity": affinity if affinity else None,
                        "containers": [
                            {
                                "name": sanitized_name,
                                "image": f"{self.config.image_registry}/{sanitized_name}:{self.config.image_tag}",
                                "imagePullPolicy": "IfNotPresent",
                                "resources": resources,
                                "securityContext": container_security_context if self.config.enable_security_hardening else None,
                                "ports": [
                                    {"name": "service-port", "containerPort": 8080, "protocol": "TCP"},
                                    {"name": "gtp-u-port", "containerPort": 2152, "protocol": "UDP"},
                                    {"name": "metrics-port", "containerPort": 9100, "protocol": "TCP"},
                                ],
                                "env": [
                                    {"name": "CNF_CONTAINER_ID", "value": container.id},
                                    {"name": "CNF_TARGET_NODE_ID", "value": target_node_id},
                                    {"name": "CNF_CRITICALITY", "value": container.criticality},
                                    {"name": "CNF_BASE_CAPACITY_REQ_SEC", "value": str(container.base_processing_capacity_req)},
                                ],
                                "readinessProbe": {
                                    "httpGet": {"path": "/healthz", "port": 8080},
                                    "initialDelaySeconds": 2,
                                    "periodSeconds": 5,
                                },
                                "livenessProbe": {
                                    "httpGet": {"path": "/livez", "port": 8080},
                                    "initialDelaySeconds": 5,
                                    "periodSeconds": 10,
                                },
                            }
                        ],
                    },
                },
            },
        }

        spec_template = deployment["spec"]["template"]["spec"]
        if spec_template["affinity"] is None:
            del spec_template["affinity"]
        if spec_template["containers"][0]["securityContext"] is None:
            del spec_template["containers"][0]["securityContext"]

        return deployment

    def generate_service(self, container: ContainerNode) -> Dict[str, Any]:
        """Generates Kubernetes Service for container intra-cluster service discovery."""
        sanitized_name = container.id.lower().replace("_", "-")
        app_label = f"cnf-{sanitized_name}"

        return {
            "apiVersion": "v1",
            "kind": "Service",
            "metadata": {
                "name": f"svc-{sanitized_name}",
                "namespace": self.config.namespace,
                "labels": {
                    "app.kubernetes.io/name": app_label,
                    "app.kubernetes.io/part-of": "6g-cnf-orchestration",
                },
            },
            "spec": {
                "type": "ClusterIP",
                "selector": {
                    "app.kubernetes.io/name": app_label,
                },
                "ports": [
                    {"name": "http-api", "port": 8080, "targetPort": 8080, "protocol": "TCP"},
                    {"name": "metrics", "port": 9100, "targetPort": 9100, "protocol": "TCP"},
                ],
            },
        }

    def generate_n9_forwarding_configmap(
        self,
        placement_solution: PlacementSolution,
        physical_nodes: List[PhysicalNode],
    ) -> Dict[str, Any]:
        """Generates routing ConfigMap for 3GPP TS 23.501 SSC Mode 3 N9 Make-Before-Break migration."""
        node_ip_map: Dict[str, str] = {}
        for idx, node in enumerate(physical_nodes):
            ip_suffix = 10 + (idx % 240)
            node_ip_map[node.id] = f"192.168.109.{ip_suffix}"

        tunnel_routes: Dict[str, Any] = {}
        for c_id, node_id in placement_solution.container_to_node.items():
            if "upf" in c_id.lower() or "v2x" in c_id.lower():
                tunnel_routes[c_id] = {
                    "serving_node_id": node_id,
                    "tunnel_endpoint_ip": node_ip_map.get(node_id, "192.168.109.10"),
                    "gtp_u_port": 2152,
                    "ssc_mode": 3,
                    "max_downtime_sla_ms": 30.0,
                    "multus_interface": "net1",
                }

        return {
            "apiVersion": "v1",
            "kind": "ConfigMap",
            "metadata": {
                "name": "n9-forwarding-routing-table",
                "namespace": self.config.namespace,
                "labels": {
                    "app.kubernetes.io/part-of": "6g-cnf-orchestration",
                    "routing.6g.io/protocol": "3gpp-ssc-mode-3-mbb",
                },
            },
            "data": {
                "n9_routes.json": json.dumps(tunnel_routes, indent=2),
                "node_endpoints.json": json.dumps(node_ip_map, indent=2),
            },
        }

    def generate_bundle(
        self,
        placement_solution: PlacementSolution,
        app_graph: ApplicationGraph,
        physical_nodes: List[PhysicalNode],
        communities: Optional[List[MicroserviceCommunity]] = None,
    ) -> GeneratedManifestBundle:
        """Builds the complete suite of Kubernetes YAML manifests from a PlacementSolution."""
        container_to_comm: Dict[str, int] = {}
        if communities:
            for comm in communities:
                for cid in comm.container_ids:
                    container_to_comm[cid] = comm.id

        nads = self.generate_network_attachment_definitions()

        config_map = self.generate_n9_forwarding_configmap(placement_solution, physical_nodes)
        config_maps = [config_map]

        deployments: List[Dict[str, Any]] = []
        services: List[Dict[str, Any]] = []
        active_nodes_set: Set[str] = set()

        for c_id, target_node_id in placement_solution.container_to_node.items():
            container = app_graph.containers.get(c_id)
            if not container:
                continue

            active_nodes_set.add(target_node_id)
            comm_id = container_to_comm.get(c_id)

            deploy = self.generate_deployment(
                container=container,
                target_node_id=target_node_id,
                community_id=comm_id,
            )
            deployments.append(deploy)

            svc = self.generate_service(container)
            services.append(svc)

        all_documents: List[Dict[str, Any]] = []
        all_documents.extend(nads)
        all_documents.extend(config_maps)
        all_documents.extend(services)
        all_documents.extend(deployments)

        raw_yaml_str = yaml.dump_all(all_documents, sort_keys=False, default_flow_style=False)

        return GeneratedManifestBundle(
            network_attachment_definitions=nads,
            deployments=deployments,
            services=services,
            config_maps=config_maps,
            raw_yaml=raw_yaml_str,
            manifest_count=len(all_documents),
            container_count=len(deployments),
            active_edge_nodes=sorted(list(active_nodes_set)),
        )

    def save_bundle_to_disk(
        self,
        bundle: GeneratedManifestBundle,
        output_dir: str,
        single_file_name: str = "orchestration_6g_k8s_manifests.yaml",
    ) -> Dict[str, str]:
        """Saves the manifest bundle to specified directory both as a consolidated YAML file"""
        os.makedirs(output_dir, exist_ok=True)
        paths: Dict[str, str] = {}

        consolidated_path = os.path.join(output_dir, single_file_name)
        with open(consolidated_path, "w", encoding="utf-8") as f:
            f.write(bundle.raw_yaml)
        paths["consolidated"] = consolidated_path

        for folder_name, docs in [
            ("crds", bundle.network_attachment_definitions),
            ("configmaps", bundle.config_maps),
            ("services", bundle.services),
            ("deployments", bundle.deployments),
        ]:
            folder_path = os.path.join(output_dir, folder_name)
            os.makedirs(folder_path, exist_ok=True)
            for doc in docs:
                name = doc["metadata"]["name"]
                doc_path = os.path.join(folder_path, f"{name}.yaml")
                with open(doc_path, "w", encoding="utf-8") as f:
                    yaml.dump(doc, f, sort_keys=False, default_flow_style=False)
            paths[folder_name] = folder_path

        return paths
