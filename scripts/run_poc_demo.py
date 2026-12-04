"""Runs the offline V2X CPM closed-loop PoC demonstration."""

from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT_DIR))

if sys.stdout:
    sys.stdout.reconfigure(encoding="utf-8")
if sys.stderr:
    sys.stderr.reconfigure(encoding="utf-8")

from src.orchestrator.oran_xapp.xapp_core import ORANNearRTRICxApp, ORANxAppConfig
from src.orchestrator.traffic_generator import TrafficGeneratorConfig, V2XCPMTrafficGenerator


def main() -> int:
    config = ORANxAppConfig(
        xapp_name="v2x-cnf-mobility-xapp",
        ran_function_id=1,
        sla_latency_threshold_ms=1.0,
        enable_mbb_migration=True,
    )
    xapp = ORANNearRTRICxApp(config=config)

    traffic_cfg = TrafficGeneratorConfig(
        num_vehicles=40,
        packet_rate_hz=10.0,
        payload_size_kb=10.0,
        test_duration_s=5.0,
        sla_latency_deadline_ms=1.0,
        random_seed=42,
    )
    generator = V2XCPMTrafficGenerator(config=traffic_cfg, xapp_instance=xapp)

    t_start = time.perf_counter()
    report = generator.run_benchmark()
    elapsed = time.perf_counter() - t_start

    perf = report["performance_metrics"]
    e2e = perf["e2e_latency_ms"]
    drl = perf["drl_inference_latency_ms"]
    sla = report["sla_compliance"]

    out_file = ROOT_DIR / "reports" / "poc_verification_report.json"
    generator.save_report(report, str(out_file))

    print(f"Nodes: {len(xapp.nodes_dict)}, Fleet: {traffic_cfg.num_vehicles} CAV, Elapsed: {elapsed:.2f} s")
    print(f"Packets: {perf['total_cpm_packets_sent']} ({perf['throughput_packets_per_second']:.1f} msg/s)")
    print(f"E2E latency: mean={e2e['mean']:.4f} ms, p95={e2e['p95']:.4f} ms, DRL={drl['mean']:.4f} ms")
    print(f"MBB migrations: {perf['mbb_migrations_count']}, Drops: {perf['packet_drop_count']}")
    print(f"SLA (<=1.0 ms): {sla['sla_adherence_percentage']:.2f}%, Verdict: {report['validation_verdict']}")
    print(f"Report: {out_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
