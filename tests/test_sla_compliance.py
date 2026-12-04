"""Tests for SLA compliance monitoring and CLI."""

import json
import subprocess
import sys
from pathlib import Path
import yaml

from src.orchestrator.sla_compliance_monitor import (
    SLAComplianceMonitor,
    SLAComplianceReport,
)

BASE_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = BASE_DIR / "config" / "sla_profile_v2x_urllc.yaml"
POC_REPORT_PATH = BASE_DIR / "reports" / "poc_verification_report.json"


def test_sla_profile_schema_validation():
    """Verifies that the YAML SLA profile adheres to GSMA NG.116 and 3GPP TS 28.541."""
    assert CONFIG_PATH.is_file(), f"Profile not found at {CONFIG_PATH}"

    with open(CONFIG_PATH, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f)

    assert data["slice_profile_id"] == "NEST-V2X-URLLC-001"
    assert data["service_identification"]["sst"] == 2
    assert data["service_identification"]["sd"] == "000002"

    ng116 = data["gsma_ng116_attributes"]
    assert "availability" in ng116
    assert ng116["availability"]["target_pct"] == 99.999
    assert ng116["latency"]["max_e2e_allowable_ms"] == 1.00
    assert ng116["latency"]["mean_e2e_target_ms"] == 0.70
    assert ng116["reliability_and_loss"]["handover_packet_drop_count"] == 0

    credits = data["financial_service_credits"]
    assert "tier_1_minor" in credits
    assert "tier_2_moderate" in credits
    assert "tier_3_critical" in credits


def test_sla_compliance_poc_report_ingestion():
    """Evaluates telemetry from the official PoC verification report."""
    assert POC_REPORT_PATH.is_file(), f"PoC report missing at {POC_REPORT_PATH}"

    with open(POC_REPORT_PATH, "r", encoding="utf-8") as f:
        poc_data = json.load(f)

    monitor = SLAComplianceMonitor(CONFIG_PATH)
    report = monitor.evaluate_telemetry(poc_data, source_name="poc_verification_report.json", mrc_amount_eur=6000.0)

    assert isinstance(report, SLAComplianceReport)
    assert report.sst == 2
    assert report.sd == "000002"
    assert report.overall_compliance_pct == 100.0
    assert report.verdict == "COMPLIANT"
    assert report.penalty_tier == "TIER_0_COMPLIANT"
    assert report.penalty_credit_pct == 0.0
    assert report.penalty_credit_amount_eur == 0.0
    assert len(report.slo_scorecards) >= 5

    # Check that individual critical SLOs are PASS
    mean_lat_card = next(s for s in report.slo_scorecards if s.metric_name == "Mean E2E Latency")
    assert mean_lat_card.compliant is True

    drops_card = next(s for s in report.slo_scorecards if s.metric_name == "Handover Packet Drop Count")
    assert drops_card.compliant is True


def test_sla_breach_detection_and_penalty_math():
    """Tests various synthetic performance degradation conditions."""
    monitor = SLAComplianceMonitor(CONFIG_PATH)

    # 1. Critical breach due to packet loss during handover
    telemetry_packet_loss = {
        "mean_latency_ms": 0.65,
        "p95_latency_ms": 0.80,
        "p99_latency_ms": 0.90,
        "sla_violations_count": 0,
        "sla_adherence_percentage": 100.0,
        "packet_drop_count": 3,  # Breach
        "ping_pong_migrations": 0,
    }
    rep1 = monitor.evaluate_telemetry(telemetry_packet_loss, mrc_amount_eur=10000.0)
    assert rep1.verdict == "CRITICAL_BREACH"
    assert rep1.penalty_tier == "TIER_3_CRITICAL"
    assert rep1.penalty_credit_pct == 50.0
    assert rep1.penalty_credit_amount_eur == 5000.0

    # 2. Moderate breach due to 96% adherence
    telemetry_moderate = {
        "mean_latency_ms": 0.85,
        "p95_latency_ms": 0.95,
        "p99_latency_ms": 1.10,
        "sla_violations_count": 40,
        "sla_adherence_percentage": 96.0,
        "packet_drop_count": 0,
        "ping_pong_migrations": 0,
    }
    rep2 = monitor.evaluate_telemetry(telemetry_moderate, mrc_amount_eur=4000.0)
    assert rep2.verdict == "MODERATE_BREACH"
    assert rep2.penalty_tier == "TIER_2_MODERATE"
    assert rep2.penalty_credit_pct == 25.0
    assert rep2.penalty_credit_amount_eur == 1000.0


def test_cli_execution(tmp_path: Path):
    """Tests CLI entrypoint and output generation."""
    out_json = tmp_path / "test_sla_report.json"
    out_summary = tmp_path / "test_sla_summary.md"

    cmd = [
        sys.executable,
        "-m",
        "src.orchestrator.sla_compliance_monitor",
        "--config",
        str(CONFIG_PATH),
        "--input",
        str(POC_REPORT_PATH),
        "--output",
        str(out_json),
        "--export-summary",
        str(out_summary),
        "--mrc",
        "7500.0",
    ]

    res = subprocess.run(cmd, cwd=str(BASE_DIR), capture_output=True, text=True, encoding="utf-8")
    assert res.returncode == 0, f"CLI error: {res.stderr}"

    assert out_json.is_file()
    assert out_summary.is_file()

    with open(out_json, "r", encoding="utf-8") as f:
        data = json.load(f)
    assert data["verdict"] == "COMPLIANT"
    assert data["mrc_amount_eur"] == 7500.0

    summary_text = out_summary.read_text(encoding="utf-8")
    assert "Executive SLA Compliance & Credit Audit" in summary_text
    assert "EUR 7,500.00" in summary_text
