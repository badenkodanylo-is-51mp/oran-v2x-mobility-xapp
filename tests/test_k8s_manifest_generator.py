"""Tests for Kubernetes and Multus CNI manifest generation."""

import os
import sys
import json
import pytest
import yaml

if sys.platform == "win32":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.orchestrator.domain_models import (
    ContainerNode,
    ApplicationGraph,
    PhysicalNode,
    MicroserviceCommunity,
    PlacementSolution,
)
from src.orchestrator.k8s_manifest_generator import (
    K8sManifestGenerator,
    GeneratedManifestBundle,
)


@pytest.fixture
def mock_environment():
    """Builds a realistic 6G slice environment with 3 CNF containers and 2 nodes."""
    c1 = ContainerNode(
        id="cnf_upf_01",
        name="User Plane Function 01",
        vcpu_req=2.0,
        ram_req_gb=4.0,
        base_processing_capacity_req=1200.0,
        criticality="URLLC",
    )
    c2 = ContainerNode(
        id="cnf_v2x_cpm_01",
        name="V2X CPM Perception Service",
        vcpu_req=1.5,
        ram_req_gb=2.0,
        base_processing_capacity_req=800.0,
        criticality="URLLC",
    )
    c3 = ContainerNode(
        id="cnf_amf_01",
        name="Access and Mobility Management Function",
        vcpu_req=1.0,
        ram_req_gb=2.0,
        base_processing_capacity_req=600.0,
        criticality="eMBB",
    )

    containers = {c1.id: c1, c2.id: c2, c3.id: c3}
    traffic_matrix = {
        (c1.id, c2.id): 50.0,
        (c2.id, c1.id): 10.0,
    }
    call_intensity = {
        (c1.id, c2.id): 100.0,
    }
    app_graph = ApplicationGraph(
        containers=containers,
        traffic_matrix_mbps=traffic_matrix,
        call_intensity_req_sec=call_intensity,
    )

    node1 = PhysicalNode(
        id="MEC_Node_01",
        name="Tallinn Viru Edge",
        node_type="EDGE_MEC",
        vcpu_capacity=8.0,
        ram_capacity_gb=32.0,
        mu_service_rate_per_core=1200.0,
        latitude=59.436962,
        longitude=24.753574,
    )
    node2 = PhysicalNode(
        id="MEC_Node_02",
        name="Tallinn Port Edge",
        node_type="EDGE_MEC",
        vcpu_capacity=8.0,
        ram_capacity_gb=32.0,
        mu_service_rate_per_core=1200.0,
        latitude=59.4380,
        longitude=24.7580,
    )
    physical_nodes = [node1, node2]

    # Leiden community: c1 + c2 in community 0 (tight local coupling)
    comm0 = MicroserviceCommunity(
        id=0,
        container_ids=[c1.id, c2.id],
        total_vcpu_req=3.5,
        total_ram_req_gb=6.0,
        criticality="URLLC",
    )
    comm1 = MicroserviceCommunity(
        id=1,
        container_ids=[c3.id],
        total_vcpu_req=1.0,
        total_ram_req_gb=2.0,
        criticality="eMBB",
    )
    communities = [comm0, comm1]

    # Placement: comm0 on node1, comm1 on node2
    placement = PlacementSolution(
        community_to_node={0: "MEC_Node_01", 1: "MEC_Node_02"},
        container_to_node={
            c1.id: "MEC_Node_01",
            c2.id: "MEC_Node_01",
            c3.id: "MEC_Node_02",
        },
        weighted_latency_ms=0.45,
        total_power_watts=260.0,
        is_feasible=True,
    )

    return app_graph, physical_nodes, communities, placement


def test_network_attachment_definitions_generation():
    """Validates Multus CNI NetworkAttachmentDefinition CRD formatting and CNI JSON payload."""
    gen = K8sManifestGenerator()
    nads = gen.generate_network_attachment_definitions()

    assert len(nads) == 2  # N9 forwarding and N3 access
    n9_nad = nads[0]
    assert n9_nad["apiVersion"] == "k8s.cni.cncf.io/v1"
    assert n9_nad["kind"] == "NetworkAttachmentDefinition"
    assert n9_nad["metadata"]["name"] == "n9-forwarding-net"

    # Verify embedded CNI JSON
    cni_json = json.loads(n9_nad["spec"]["config"])
    assert cni_json["type"] == "macvlan"
    assert cni_json["master"] == "eth1"
    assert "subnet" in cni_json["ipam"]


def test_deployment_guaranteed_qos_and_resources(mock_environment):
    """Validates that requests strictly equal limits to enforce Kubernetes Guaranteed QoS class."""
    app_graph, _, _, _ = mock_environment
    gen = K8sManifestGenerator()

    upf_container = app_graph.containers["cnf_upf_01"]
    deploy = gen.generate_deployment(
        container=upf_container,
        target_node_id="MEC_Node_01",
        community_id=0,
    )

    assert deploy["kind"] == "Deployment"
    pod_spec = deploy["spec"]["template"]["spec"]
    container_spec = pod_spec["containers"][0]

    # Guaranteed QoS: requests == limits
    assert container_spec["resources"]["requests"]["cpu"] == "2000m"
    assert container_spec["resources"]["limits"]["cpu"] == "2000m"
    assert container_spec["resources"]["requests"]["memory"] == "4096Mi"
    assert container_spec["resources"]["limits"]["memory"] == "4096Mi"


def test_multus_pod_annotations(mock_environment):
    """Validates that Pod template annotations include Multus network interfaces net1 and net2."""
    app_graph, _, _, _ = mock_environment
    gen = K8sManifestGenerator()

    upf_container = app_graph.containers["cnf_upf_01"]
    deploy = gen.generate_deployment(
        container=upf_container,
        target_node_id="MEC_Node_01",
    )

    metadata = deploy["spec"]["template"]["metadata"]
    assert "k8s.v1.cni.cncf.io/networks" in metadata["annotations"]

    multus_networks = json.loads(metadata["annotations"]["k8s.v1.cni.cncf.io/networks"])
    net_names = [n["name"] for n in multus_networks]
    assert "n9-forwarding-net" in net_names
    assert "n3-access-net" in net_names  # UPF has N3 interface


def test_pod_affinity_and_anti_affinity_rules(mock_environment):
    """Validates Pod Affinity for Leiden communities and Pod Anti-Affinity across worker hosts."""
    app_graph, _, _, _ = mock_environment
    gen = K8sManifestGenerator()

    v2x_container = app_graph.containers["cnf_v2x_cpm_01"]
    deploy = gen.generate_deployment(
        container=v2x_container,
        target_node_id="MEC_Node_01",
        community_id=0,
    )

    pod_spec = deploy["spec"]["template"]["spec"]
    assert "affinity" in pod_spec

    # Check Pod Affinity on Leiden community
    affinity = pod_spec["affinity"]
    assert "podAffinity" in affinity
    match_expr = affinity["podAffinity"]["preferredDuringSchedulingIgnoredDuringExecution"][0]["podAffinityTerm"]["labelSelector"]["matchExpressions"][0]
    assert match_expr["key"] == "leiden.6g.io/community-id"
    assert match_expr["values"] == ["0"]

    # Check Pod Anti-Affinity
    assert "podAntiAffinity" in affinity
    assert pod_spec["nodeSelector"]["node.6g.io/site-id"] == "MEC_Node_01"


def test_security_context_hardening(mock_environment):
    """Validates Linux SecurityContext drops ALL capabilities and adds NET_ADMIN for GTP-U."""
    app_graph, _, _, _ = mock_environment
    gen = K8sManifestGenerator()

    c = app_graph.containers["cnf_upf_01"]
    deploy = gen.generate_deployment(c, "MEC_Node_01")
    sec_ctx = deploy["spec"]["template"]["spec"]["containers"][0]["securityContext"]

    assert sec_ctx["readOnlyRootFilesystem"] is True
    assert sec_ctx["allowPrivilegeEscalation"] is False
    assert "ALL" in sec_ctx["capabilities"]["drop"]
    assert "NET_ADMIN" in sec_ctx["capabilities"]["add"]


def test_n9_forwarding_configmap_generation(mock_environment):
    """Validates that ConfigMap contains valid N9 forwarding routing data for 3GPP SSC Mode 3."""
    _, physical_nodes, _, placement = mock_environment
    gen = K8sManifestGenerator()

    cfg_map = gen.generate_n9_forwarding_configmap(placement, physical_nodes)
    assert cfg_map["kind"] == "ConfigMap"
    assert cfg_map["metadata"]["name"] == "n9-forwarding-routing-table"

    routes = json.loads(cfg_map["data"]["n9_routes.json"])
    assert "cnf_upf_01" in routes
    assert routes["cnf_upf_01"]["serving_node_id"] == "MEC_Node_01"
    assert routes["cnf_upf_01"]["ssc_mode"] == 3
    assert routes["cnf_upf_01"]["gtp_u_port"] == 2152


def test_generate_bundle_and_yaml_serialization(mock_environment):
    """Validates end-to-end bundle generation and safe multi-document YAML parsing."""
    app_graph, physical_nodes, communities, placement = mock_environment
    gen = K8sManifestGenerator()

    bundle = gen.generate_bundle(placement, app_graph, physical_nodes, communities)

    assert isinstance(bundle, GeneratedManifestBundle)
    assert bundle.container_count == 3
    assert len(bundle.deployments) == 3
    assert len(bundle.services) == 3
    assert len(bundle.network_attachment_definitions) == 2
    assert len(bundle.config_maps) == 1
    assert bundle.manifest_count == 9  # 2 NADs + 1 CM + 3 Svcs + 3 Deploys

    # Verify YAML parses cleanly back into Python objects
    parsed_docs = list(yaml.safe_load_all(bundle.raw_yaml))
    assert len(parsed_docs) == 9
    kinds = [doc["kind"] for doc in parsed_docs]
    assert kinds.count("Deployment") == 3
    assert kinds.count("Service") == 3
    assert kinds.count("NetworkAttachmentDefinition") == 2
    assert kinds.count("ConfigMap") == 1


def test_save_bundle_to_disk(tmp_path, mock_environment):
    """Validates disk persistence both as consolidated YAML and structured split folders."""
    app_graph, physical_nodes, communities, placement = mock_environment
    gen = K8sManifestGenerator()
    bundle = gen.generate_bundle(placement, app_graph, physical_nodes, communities)

    out_dir = str(tmp_path / "k8s_manifests")
    paths = gen.save_bundle_to_disk(bundle, out_dir)

    assert os.path.exists(paths["consolidated"])
    assert os.path.exists(os.path.join(paths["deployments"], "deployment-cnf-upf-01.yaml"))
    assert os.path.exists(os.path.join(paths["services"], "svc-cnf-upf-01.yaml"))
    assert os.path.exists(os.path.join(paths["crds"], "n9-forwarding-net.yaml"))
    assert os.path.exists(os.path.join(paths["configmaps"], "n9-forwarding-routing-table.yaml"))
