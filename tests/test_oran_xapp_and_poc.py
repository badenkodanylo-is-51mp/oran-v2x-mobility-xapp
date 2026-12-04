"""Tests for Near-RT RIC xApp, HTTP server, and Helm chart."""

import os
import sys
import json
import socket
import urllib.request
import yaml

if sys.platform == "win32":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.orchestrator.oran_xapp.xapp_core import (
    ORANNearRTRICxApp,
    ORANxAppConfig,
    E2IndicationHeader,
    E2KPMTelemetry,
    E2ControlOutcome,
)
from src.orchestrator.oran_xapp.xapp_server import ORANxAppHTTPServer
from src.orchestrator.traffic_generator import (
    V2XCPMTrafficGenerator,
    TrafficGeneratorConfig,
)


def get_free_port() -> int:
    """Finds an available TCP port for ephemeral HTTP server testing."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("", 0))
        return s.getsockname()[1]


def test_oran_xapp_initialization():
    """Verifies xApp initialization, MEC node topology, and default state."""
    config = ORANxAppConfig(xapp_name="test-v2x-xapp", ran_function_id=1)
    xapp = ORANNearRTRICxApp(config=config)

    assert xapp.config.xapp_name == "test-v2x-xapp"
    assert xapp.config.ran_function_id == 1
    # Check 19 Edge MEC sites + 1 Central Cloud
    assert len(xapp.nodes_dict) == 20
    assert "MEC_Node_01" in xapp.nodes_dict
    assert "MEC_Node_19" in xapp.nodes_dict
    assert "CENTRAL_CLOUD" in xapp.nodes_dict

    stats = xapp.get_summary_stats()
    assert stats["status"] == "HEALTHY"
    assert stats["total_indications_received"] == 0


def test_oran_xapp_indication_handling():
    """Verifies E2 indication handling, sub-millisecond inference, and control outcome."""
    xapp = ORANNearRTRICxApp()

    header = E2IndicationHeader(
        ran_function_id=1,
        ue_id="CAV_TEST_42",
        cell_id="MEC_Node_03",
        timestamp_ms=1000.0,
        sequence_number=1,
    )
    telemetry = E2KPMTelemetry(
        rsrp_dbm=-82.0,
        sinr_db=15.5,
        is_los=True,
        queue_length=2,
        packet_arrival_rate_pps=5000.0,
        edge_cpu_utilization=0.40,
        candidate_cell_id="MEC_Node_04",
        candidate_edge_cpu_utilization=0.35,
        vehicle_speed_mps=14.0,
        vehicle_position_x=150.0,
        vehicle_position_y=200.0,
        heading_deg=45.0,
    )

    # Warmup
    _ = xapp.handle_e2_indication(header, telemetry)
    outcome = xapp.handle_e2_indication(header, telemetry)

    assert isinstance(outcome, E2ControlOutcome)
    assert outcome.status == "SUCCESS"
    assert outcome.ue_id == "CAV_TEST_42"
    assert outcome.action_type in ("HOLD", "MIGRATE_EDGE_MBB", "OFFLOAD_CLOUD")
    assert outcome.inference_latency_ms < 5.0  # Ultra-fast DRL inference (< 5 ms)
    assert outcome.packet_loss_count == 0  # MBB guarantees zero packet drop
    assert outcome.target_mec_ip.startswith("10.244.")

    # Check that xApp internal statistics updated
    stats = xapp.get_summary_stats()
    assert stats["total_indications_received"] == 2
    assert stats["total_control_dispatched"] == 2


def test_oran_xapp_prometheus_metrics():
    """Verifies standard Prometheus exposition text formatting."""
    xapp = ORANNearRTRICxApp()

    # Process one indication
    header = E2IndicationHeader(1, "CAV_PROM", "MEC_Node_01", 100.0)
    telem = E2KPMTelemetry(-70.0, 20.0, True, 1, 5000.0, 0.3)
    xapp.handle_e2_indication(header, telem)

    metrics_text = xapp.generate_prometheus_metrics()
    assert "# HELP oran_xapp_indications_total" in metrics_text
    assert "# TYPE oran_xapp_indications_total counter" in metrics_text
    assert 'oran_xapp_indications_total{xapp="v2x-cnf-mobility-xapp"} 1' in metrics_text
    assert "# HELP oran_xapp_inference_latency_ms_avg" in metrics_text


def test_oran_xapp_http_server():
    """Verifies live HTTP server endpoints for health, metrics, and E2 indications."""
    port = get_free_port()
    xapp = ORANNearRTRICxApp()
    server = ORANxAppHTTPServer(xapp=xapp, host="127.0.0.1", port=port)
    server.start()

    base_url = f"http://127.0.0.1:{port}"
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(f"{base_url}/health/alive", timeout=3.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "alive"

        with opener.open(f"{base_url}/health/ready", timeout=3.0) as resp:
            assert resp.status == 200
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "ready"

        with opener.open(f"{base_url}/metrics", timeout=3.0) as resp:
            assert resp.status == 200
            content = resp.read().decode("utf-8")
            assert "oran_xapp_indications_total" in content

        sub_req = urllib.request.Request(
            f"{base_url}/ric/v1/subscriptions",
            data=json.dumps({"subscription_id": "sub_test_01", "criteria": {"kpm": True}}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(sub_req, timeout=3.0) as resp:
            assert resp.status == 201
            data = json.loads(resp.read().decode("utf-8"))
            assert data["status"] == "CREATED"

        ind_payload = {
            "header": {
                "ran_function_id": 1,
                "ue_id": "CAV_HTTP_01",
                "cell_id": "MEC_Node_02",
                "timestamp_ms": 2000.0,
                "sequence_number": 5,
            },
            "telemetry": {
                "rsrp_dbm": -88.0,
                "sinr_db": 12.0,
                "is_los": True,
                "queue_length": 3,
                "packet_arrival_rate_pps": 5000.0,
                "edge_cpu_utilization": 0.55,
                "candidate_cell_id": "MEC_Node_03",
                "candidate_edge_cpu_utilization": 0.30,
                "vehicle_speed_mps": 12.5,
                "vehicle_position_x": 300.0,
                "vehicle_position_y": 150.0,
                "heading_deg": 90.0,
            },
        }
        ind_req = urllib.request.Request(
            f"{base_url}/ric/v1/e2/indication",
            data=json.dumps(ind_payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with opener.open(ind_req, timeout=3.0) as resp:
            assert resp.status == 200
            outcome = json.loads(resp.read().decode("utf-8"))
            assert outcome["status"] == "SUCCESS"
            assert outcome["ue_id"] == "CAV_HTTP_01"
            assert "action_type" in outcome

    finally:
        server.stop()


def test_traffic_generator_in_memory_benchmark(tmp_path):
    """Verifies that V2X CPM Traffic Generator executes and satisfies SLA requirements."""
    config = TrafficGeneratorConfig(
        num_vehicles=10,
        packet_rate_hz=10.0,
        test_duration_s=1.0,  # Fast 1.0s run (100 CPM packets)
        sla_latency_deadline_ms=1.0,
        random_seed=123,
    )
    xapp = ORANNearRTRICxApp()
    generator = V2XCPMTrafficGenerator(config=config, xapp_instance=xapp)

    report = generator.run_benchmark()
    assert report["performance_metrics"]["total_cpm_packets_sent"] == 100
    assert report["performance_metrics"]["packet_drop_count"] == 0
    assert report["performance_metrics"]["e2e_latency_ms"]["mean"] < 1.0
    assert report["sla_compliance"]["sla_adherence_percentage"] > 95.0
    assert report["validation_verdict"] == "PASS"

    out_file = str(tmp_path / "test_report.json")
    generator.save_report(report, out_file)
    assert os.path.exists(out_file)


def test_helm_chart_yaml_syntax():
    """Verifies that Helm Chart YAML files are well-formed and valid."""
    chart_dir = os.path.join(
        os.path.dirname(__file__), "..", "deploy", "helm", "oran-6g-orchestrator"
    )
    chart_yaml = os.path.join(chart_dir, "Chart.yaml")
    values_yaml = os.path.join(chart_dir, "values.yaml")

    assert os.path.isfile(chart_yaml), f"Chart.yaml not found at {chart_yaml}"
    assert os.path.isfile(values_yaml), f"values.yaml not found at {values_yaml}"

    with open(chart_yaml, "r", encoding="utf-8") as f:
        chart_data = yaml.safe_load(f)
    assert chart_data["name"] == "oran-6g-orchestrator"
    assert chart_data["version"] == "1.4.0"

    with open(values_yaml, "r", encoding="utf-8") as f:
        values_data = yaml.safe_load(f)
    assert values_data["xapp"]["name"] == "v2x-cnf-mobility-xapp"
    assert values_data["multus"]["enabled"] is True
    assert values_data["resources"]["limits"]["cpu"] == "2000m"
