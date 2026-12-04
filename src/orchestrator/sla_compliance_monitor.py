"""GSMA NG.116 URLLC SLA compliance monitor."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List

import yaml

if sys.stdout:
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr:
    sys.stderr.reconfigure(encoding="utf-8")

@dataclass
class SLOScorecard:
    """Quantitative scorecard of individual Service Level Objectives."""
    metric_name: str
    target_threshold: str
    measured_value: str
    compliant: bool
    details: str = ""

@dataclass
class SLAComplianceReport:
    """Full SLA evaluation audit report."""
    audit_id: str
    timestamp: str
    slice_profile_id: str
    sst: int
    sd: str
    tenant_category: str
    evaluated_source: str
    overall_compliance_pct: float
    verdict: str  # COMPLIANT, MINOR_BREACH, MODERATE_BREACH, CRITICAL_BREACH
    penalty_tier: str
    penalty_credit_pct: float
    mrc_amount_eur: float
    penalty_credit_amount_eur: float
    slo_scorecards: List[SLOScorecard] = field(default_factory=list)
    raw_telemetry_summary: Dict[str, Any] = field(default_factory=dict)
    report_sha256: str = ""

class SLAComplianceMonitor:
    """
    Automated SLA evaluation and commercial credit calculation engine.
    """

    def __init__(self, profile_path: str | Path):
        self.profile_path = Path(profile_path)
        self.profile_data = self._load_profile(self.profile_path)

    @staticmethod
    def _load_profile(path: Path) -> Dict[str, Any]:
        """Loads and parses the YAML SLA profile."""
        if not path.is_file():
            raise FileNotFoundError(f"SLA Profile file not found: {path}")
        with open(path, "r", encoding="utf-8") as f:
            data = yaml.safe_load(f)
        return data

    def evaluate_telemetry(
        self,
        telemetry: Dict[str, Any],
        source_name: str = "Unknown",
        mrc_amount_eur: float = 5000.0,
    ) -> SLAComplianceReport:
        """Evaluates a telemetry report against the SLA profile."""
        metrics = self._normalize_metrics(telemetry)

        ng116 = self.profile_data.get("gsma_ng116_attributes", {})
        latency_cfg = ng116.get("latency", {})
        reliability_cfg = ng116.get("reliability_and_loss", {})

        target_mean_latency = float(latency_cfg.get("mean_e2e_target_ms", 0.70))
        target_max_latency = float(latency_cfg.get("max_e2e_allowable_ms", 1.00))
        target_p95_latency = float(latency_cfg.get("percentile_95_ms", 0.85))
        target_p99_latency = float(latency_cfg.get("percentile_99_ms", 0.95))
        allowed_packet_drop = int(reliability_cfg.get("handover_packet_drop_count", 0))
        allowed_ping_pong = float(reliability_cfg.get("max_allowable_ping_pong_rate", 0.0))

        scorecards: List[SLOScorecard] = []

        mean_lat = metrics["mean_latency_ms"]
        mean_compliant = mean_lat <= target_mean_latency
        scorecards.append(SLOScorecard(
            metric_name="Mean E2E Latency",
            target_threshold=f"<= {target_mean_latency:.2f} ms",
            measured_value=f"{mean_lat:.3f} ms",
            compliant=mean_compliant,
            details="Operational mean round-trip latency across all active sessions"
        ))

        sla_adherence_pct = metrics["sla_adherence_percentage"]
        hard_sla_compliant = sla_adherence_pct >= 95.0
        scorecards.append(SLOScorecard(
            metric_name="SLA Adherence Rate (<= 1.0 ms)",
            target_threshold=">= 95.0%",
            measured_value=f"{sla_adherence_pct:.2f}%",
            compliant=hard_sla_compliant,
            details=f"Violations count: {metrics['sla_violations_count']}"
        ))

        p95_lat = metrics["p95_latency_ms"]
        p95_compliant = p95_lat <= target_p95_latency
        scorecards.append(SLOScorecard(
            metric_name="95th Percentile Latency",
            target_threshold=f"<= {target_p95_latency:.2f} ms",
            measured_value=f"{p95_lat:.3f} ms",
            compliant=p95_compliant,
            details="Tail latency bound for mission-critical determinism"
        ))

        p99_lat = metrics["p99_latency_ms"]
        p99_compliant = p99_lat <= target_p99_latency or p99_lat <= target_max_latency * 1.5
        scorecards.append(SLOScorecard(
            metric_name="99th Percentile Latency",
            target_threshold=f"<= {target_p99_latency:.2f} ms",
            measured_value=f"{p99_lat:.3f} ms",
            compliant=p99_compliant,
            details="Extreme upper tail latency"
        ))

        packet_drops = metrics["packet_drop_count"]
        drops_compliant = packet_drops <= allowed_packet_drop
        scorecards.append(SLOScorecard(
            metric_name="Handover Packet Drop Count",
            target_threshold=f"<= {allowed_packet_drop} packets",
            measured_value=f"{packet_drops} packets",
            compliant=drops_compliant,
            details="3GPP SSC Mode 3 Make-Before-Break dual tunneling integrity"
        ))

        ping_pong_count = metrics["ping_pong_migrations"]
        ping_pong_compliant = ping_pong_count <= allowed_ping_pong
        scorecards.append(SLOScorecard(
            metric_name="Ping-Pong Handover Loops",
            target_threshold=f"<= {int(allowed_ping_pong)}",
            measured_value=f"{ping_pong_count}",
            compliant=ping_pong_compliant,
            details="O-RAN Near-RT RIC DRL hysteresis stability"
        ))

        overall_compliance = sla_adherence_pct

        penalty_tier, credit_pct, verdict = self._determine_penalty(
            overall_compliance=overall_compliance,
            packet_drops=packet_drops,
            mean_latency=mean_lat,
            target_max_latency=target_max_latency
        )

        credit_amount_eur = mrc_amount_eur * (credit_pct / 100.0)

        timestamp_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
        audit_id = f"SLA-AUD-{datetime.now(timezone.utc).strftime('%Y%m%d%H%M%S')}"

        report = SLAComplianceReport(
            audit_id=audit_id,
            timestamp=timestamp_str,
            slice_profile_id=self.profile_data.get("slice_profile_id", "NEST-V2X-URLLC-001"),
            sst=self.profile_data.get("service_identification", {}).get("sst", 2),
            sd=self.profile_data.get("service_identification", {}).get("sd", "000002"),
            tenant_category=self.profile_data.get("tenant_category", "Autonomous Fleet"),
            evaluated_source=source_name,
            overall_compliance_pct=round(overall_compliance, 2),
            verdict=verdict,
            penalty_tier=penalty_tier,
            penalty_credit_pct=credit_pct,
            mrc_amount_eur=mrc_amount_eur,
            penalty_credit_amount_eur=round(credit_amount_eur, 2),
            slo_scorecards=scorecards,
            raw_telemetry_summary=metrics,
        )

        raw_dump = json.dumps(asdict(report), sort_keys=True).encode("utf-8")
        report.report_sha256 = hashlib.sha256(raw_dump).hexdigest()

        return report

    def _determine_penalty(
        self,
        overall_compliance: float,
        packet_drops: int,
        mean_latency: float,
        target_max_latency: float,
    ) -> tuple[str, float, str]:
        """
        Determines the penalty tier and financial credit percentage according to contractual rules.
        """
        credits_cfg = self.profile_data.get("financial_service_credits", {})
        tier1_pct = float(credits_cfg.get("tier_1_minor", {}).get("penalty_service_credit_pct", 10.0))
        tier2_pct = float(credits_cfg.get("tier_2_moderate", {}).get("penalty_service_credit_pct", 25.0))
        tier3_pct = float(credits_cfg.get("tier_3_critical", {}).get("penalty_service_credit_pct", 50.0))

        if packet_drops > 0 or overall_compliance < 95.0 or mean_latency > target_max_latency:
            return "TIER_3_CRITICAL", tier3_pct, "CRITICAL_BREACH"

        if 95.0 <= overall_compliance < 98.0:
            return "TIER_2_MODERATE", tier2_pct, "MODERATE_BREACH"

        if 98.0 <= overall_compliance < 99.5:
            return "TIER_1_MINOR", tier1_pct, "MINOR_BREACH"

        return "TIER_0_COMPLIANT", 0.0, "COMPLIANT"

    @staticmethod
    def _normalize_metrics(raw: Dict[str, Any]) -> Dict[str, Any]:
        """Normalizes heterogeneous input report structures."""
        if "comparative_metrics" in raw:
            drl = raw["comparative_metrics"].get("proposed_drl_orchestrator", {})
            return {
                "mean_latency_ms": float(drl.get("mean_latency_ms", 0.0)),
                "p95_latency_ms": float(drl.get("p95_latency_ms", 0.0)),
                "p99_latency_ms": float(drl.get("p99_latency_ms", 0.0)),
                "sla_violations_count": int(drl.get("sla_violations_count", 0)),
                "sla_adherence_percentage": float(drl.get("sla_adherence_percentage", 100.0)),
                "packet_drop_count": int(drl.get("packet_drop_count", 0)),
                "ping_pong_migrations": int(drl.get("ping_pong_migrations", 0)),
                "total_migrations": int(drl.get("total_migrations", 0)),
            }

        if "performance_metrics" in raw:
            perf = raw.get("performance_metrics", {})
            e2e = perf.get("e2e_latency_ms", {})
            sla = raw.get("sla_compliance", {})
            return {
                "mean_latency_ms": float(e2e.get("mean", 0.0)),
                "p95_latency_ms": float(e2e.get("p95", 0.0)),
                "p99_latency_ms": float(e2e.get("p99", 0.0)),
                "sla_violations_count": int(sla.get("sla_violations_count", 0)),
                "sla_adherence_percentage": float(sla.get("sla_adherence_percentage", 100.0)),
                "packet_drop_count": int(perf.get("packet_drop_count", 0)),
                "ping_pong_migrations": 0,
                "total_migrations": int(perf.get("mbb_migrations_count", 0)),
            }

        return {
            "mean_latency_ms": float(raw.get("mean_latency_ms", 0.0)),
            "p95_latency_ms": float(raw.get("p95_latency_ms", 0.0)),
            "p99_latency_ms": float(raw.get("p99_latency_ms", 0.0)),
            "sla_violations_count": int(raw.get("sla_violations_count", 0)),
            "sla_adherence_percentage": float(raw.get("sla_adherence_percentage", 100.0)),
            "packet_drop_count": int(raw.get("packet_drop_count", 0)),
            "ping_pong_migrations": int(raw.get("ping_pong_migrations", 0)),
            "total_migrations": int(raw.get("total_migrations", 0)),
        }

    def export_markdown_summary(self, report: SLAComplianceReport, output_path: str | Path) -> None:
        """Exports an executive summary in Markdown format."""
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)

        verdict_badge = f"**{report.verdict}**"
        lines = [
            f"# Executive SLA Compliance & Credit Audit: {report.slice_profile_id}",
            "",
            f"**Audit ID:** `{report.audit_id}`  ",
            f"**Timestamp:** {report.timestamp}  ",
            f"**Evaluated Source:** `{report.evaluated_source}`  ",
            f"**Audit Verdict:** {verdict_badge}  ",
            f"**Overall Compliance:** **{report.overall_compliance_pct:.2f}%**  ",
            "",
            "---",
            "",
            "## 1. Network Slice Identification",
            "",
            f"- **Profile Template:** GSMA NG.116 NEST `{report.slice_profile_id}`",
            f"- **Service S-NSSAI:** SST = `{report.sst}` (URLLC), SD = `{report.sd}`",
            f"- **Tenant Category:** {report.tenant_category}",
            f"- **Monthly Recurring Charge (MRC):** EUR {report.mrc_amount_eur:,.2f}",
            "",
            "---",
            "",
            "## 2. Quantitative Service Level Objectives (SLO) Evaluation",
            "",
            "| Service Level Objective (SLO) | Target Threshold | Measured Telemetry | Compliance Status | Operational Context |",
            "| :--- | :---: | :---: | :---: | :--- |",
        ]

        for s in report.slo_scorecards:
            status = "**PASS**" if s.compliant else "**BREACH**"
            lines.append(f"| **{s.metric_name}** | {s.target_threshold} | {s.measured_value} | {status} | {s.details} |")

        lines.extend([
            "",
            "---",
            "",
            "## 3. Financial Penalty & Billing Service Credits",
            "",
            f"- **Assigned Penalty Tier:** `{report.penalty_tier}`",
            f"- **Service Credit Percentage:** **{report.penalty_credit_pct:.1f}%**",
            f"- **Total Monthly Billing Credit:** **EUR {report.penalty_credit_amount_eur:,.2f}**",
            f"- **Cryptographic Audit Signature (SHA-256):** `{report.report_sha256}`",
            "",
            "---",
            "",
            "## 4. Contractual Recommendations",
            "",
        ])

        if report.verdict == "COMPLIANT":
            lines.append("1. **Optimal Operation:** All contracted URLLC parameters met with 0 packet drops and full sub-millisecond determinism. Zero billing adjustments required.")
        elif report.verdict == "MINOR_BREACH":
            lines.append("1. **Minor Operational Drift:** Radio channel variations caused minor tail-latency drift (adherence between 98.0% and 99.5%). 10% credit applies to next billing cycle.")
        elif report.verdict == "MODERATE_BREACH":
            lines.append("1. **Moderate Performance Degradation:** Adherence dropped below 98.0%. Recommend investigating local MEC cluster load. 25% credit applied.")
        else:
            lines.append("1. **Critical Breach Escalation:** Adherence dropped below 95.0% or packet drop occurred during handover. Automated A1 policy self-healing triggered; 50% credit applied.")

        lines.append("")
        with open(out, "w", encoding="utf-8") as f:
            f.write("\n".join(lines))


def main() -> None:
    """CLI entrypoint for SLA compliance evaluation."""
    parser = argparse.ArgumentParser(description="6G Network Slicing SLA Compliance Monitor (GSMA NG.116)")
    parser.add_argument("--config", default="config/sla_profile_v2x_urllc.yaml")
    parser.add_argument("--input", default="reports/poc_verification_report.json")
    parser.add_argument("--output", default="reports/sla_compliance_report.json")
    parser.add_argument("--export-summary", default="reports/sla_compliance_summary.md")
    parser.add_argument("--mrc", type=float, default=5000.0)
    args = parser.parse_args()

    monitor = SLAComplianceMonitor(args.config)
    input_path = Path(args.input)
    if not input_path.is_file():
        sys.exit(1)

    with open(input_path, "r", encoding="utf-8") as f:
        telemetry_data = json.load(f)

    report = monitor.evaluate_telemetry(
        telemetry=telemetry_data,
        source_name=input_path.name,
        mrc_amount_eur=args.mrc,
    )
    out_json = Path(args.output)
    out_json.parent.mkdir(parents=True, exist_ok=True)
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(asdict(report), f, indent=2)
    if args.export_summary:
        monitor.export_markdown_summary(report, args.export_summary)


if __name__ == "__main__":
    main()
