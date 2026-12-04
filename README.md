# O-RAN Near-RT RIC xApp for CNF Mobility Orchestration

Accompanying PoC repository for the Master's Thesis (Igor Sikorsky Kyiv Polytechnic Institute, FICT, Specialty F6, Group IS-51mp, 2026):

> **Intelligent Service Management Information System in Mobile Communication Networks**
> Author: Danylo Badenko | Supervisor: Alla Devedzhiogullary

## Structure

- `src/orchestrator/domain_models.py` – data structures for application graphs, physical MEC nodes, and vehicle states.
- `src/orchestrator/leiden_partitioner.py` – Leiden graph partitioning for CNF microservices.
- `src/orchestrator/mbb_migration_manager.py` – 3GPP SSC Mode 3 Make-Before-Break container migration state machine.
- `src/orchestrator/drl_migration_agent.py` – Dueling Double DQN migration policy (inference bootstrap; trained production weights are excluded).
- `src/orchestrator/oran_xapp/` – Near-RT RIC xApp core (`xapp_core.py`) and HTTP/Prometheus server (`xapp_server.py`).
- `src/orchestrator/k8s_manifest_generator.py` – Kubernetes and Multus CNI YAML manifest generator.
- `src/orchestrator/sla_compliance_monitor.py` – GSMA NG.116 URLLC SLA compliance evaluator.
- `src/orchestrator/traffic_generator.py` – synthetic V2X CPM 10 Hz load generator.
- `deploy/helm/oran-6g-orchestrator/` – Helm v3 deployment chart.
- `scripts/run_poc_demo.py` – offline closed-loop PoC runner.
- `tests/` – 37 offline unit and integration tests (including test doubles in `test_xapp_test_doubles.py`).

## Quick Start

```bash
pip install -r requirements.txt
pytest -v
python scripts/run_poc_demo.py
```
