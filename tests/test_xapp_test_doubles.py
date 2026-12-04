"""Tests for xApp using Dummy, Fake, Stub, Spy, and Mock doubles."""

from dataclasses import dataclass
from unittest.mock import MagicMock

from src.orchestrator.drl_migration_agent import (
    ACTION_HOLD,
    ACTION_MIGRATE_EDGE_MBB,
    ACTION_OFFLOAD_CLOUD,
    DRLDecision,
)
from src.orchestrator.oran_xapp.xapp_core import (
    E2IndicationHeader,
    E2KPMTelemetry,
    ORANNearRTRICxApp,
    ORANxAppConfig,
)


@dataclass
class DummyCriteria:
    """Dummy object passed only to satisfy subscription registration contract."""
    placeholder: str = "unused"


class FakeTelemetryStore:
    """Fake in-memory store substituting PostgreSQL/TimescaleDB during offline CI tests."""

    def __init__(self):
        self.records = []

    def insert_outcome(self, outcome):
        self.records.append(
            {
                "ue_id": outcome.ue_id,
                "action": outcome.action_type,
                "target": outcome.target_node_id,
                "latency_ms": outcome.estimated_e2e_latency_ms,
                "loss": outcome.packet_loss_count,
            }
        )

    def count_by_action(self, action_type: str) -> int:
        return sum(1 for r in self.records if r["action"] == action_type)


class StubDRLAgent:
    """Stub returning a fixed deterministic DRLDecision regardless of neural weights."""

    def __init__(self, forced_action: int):
        self.forced_action = forced_action

    def evaluate_decision(self, **kwargs) -> DRLDecision:
        vs = kwargs["vehicle_state"]
        return DRLDecision(
            vehicle_id=vs.vehicle_id,
            service_request_id=vs.service_request_id,
            step=vs.step,
            time_s=vs.time_s,
            action=self.forced_action,
            action_name="FORCED_STUB",
            source_node_id=vs.serving_node_id,
            target_node_id=kwargs.get("candidate_target_id") or "CENTRAL_CLOUD",
            q_values=[0.1, 0.2, 0.9],
            confidence_margin=0.7,
            inference_time_ms=0.03,
            is_los=vs.is_los,
            estimated_e2e_latency_ms=0.75,
            reward=1.0,
            reason="stub_forced_decision",
        )


class SpyMBBMigrationManager:
    """Spy wrapping the real MBB manager to record every migration call and arguments."""

    def __init__(self, real_manager):
        self._real = real_manager
        self.calls = []

    def execute_migration(self, request, mode="MAKE_BEFORE_BREAK"):
        result = self._real.execute_migration(request, mode=mode)
        self.calls.append((request.source_node_id, request.target_node_id, mode, result.packet_loss_percentage))
        return result


def _sample_header(seq: int = 1) -> E2IndicationHeader:
    return E2IndicationHeader(
        ran_function_id=1,
        ue_id="CAV_UNIT_01",
        cell_id="MEC_Node_05",
        timestamp_ms=1000.0 + seq * 100.0,
        sequence_number=seq,
    )


def test_dummy_subscription_registration():
    """Dummy pattern: verifies E2 subscription registry accepts placeholder metadata."""
    xapp = ORANNearRTRICxApp(ORANxAppConfig(xapp_name="dummy-test-xapp"))
    dummy = DummyCriteria()
    assert xapp.register_subscription("sub_e2_kpm_01", {"meta": dummy.placeholder}) is True
    assert "sub_e2_kpm_01" in xapp.active_subscriptions


def test_stub_enforces_a1_policy_guardrail_over_cloud_offload():
    """Stub pattern: forces DRL to request CLOUD offload at rho=0.45 (<0.85) under NLoS; A1 must override to MBB."""
    xapp = ORANNearRTRICxApp()
    xapp.drl_agent = StubDRLAgent(forced_action=ACTION_OFFLOAD_CLOUD)

    telem = E2KPMTelemetry(
        rsrp_dbm=-104.0,
        sinr_db=3.5,
        is_los=False,
        queue_length=4,
        packet_arrival_rate_pps=5000.0,
        edge_cpu_utilization=0.45,
        candidate_cell_id="MEC_Node_06",
        candidate_edge_cpu_utilization=0.30,
    )
    outcome = xapp.handle_e2_indication(_sample_header(1), telem)
    assert outcome.action_type == "MIGRATE_EDGE_MBB"
    assert outcome.target_node_id == "MEC_Node_06"
    assert outcome.packet_loss_count == 0


def test_spy_records_mbb_migration_invocations_and_zero_loss():
    """Spy pattern: wraps real Make-Before-Break manager to inspect call trace and verify zero packet loss."""
    xapp = ORANNearRTRICxApp()
    xapp.drl_agent = StubDRLAgent(forced_action=ACTION_MIGRATE_EDGE_MBB)
    spy = SpyMBBMigrationManager(xapp.mbb_manager)
    xapp.mbb_manager = spy

    telem = E2KPMTelemetry(
        rsrp_dbm=-98.0,
        sinr_db=6.0,
        is_los=False,
        queue_length=3,
        packet_arrival_rate_pps=5000.0,
        edge_cpu_utilization=0.55,
        candidate_cell_id="MEC_Node_07",
        candidate_edge_cpu_utilization=0.25,
    )
    outcome = xapp.handle_e2_indication(_sample_header(2), telem)
    assert outcome.status == "SUCCESS"
    assert len(spy.calls) == 1
    assert spy.calls[0] == ("MEC_Node_05", "MEC_Node_07", "MAKE_BEFORE_BREAK", 0.0)


def test_mock_verifies_mbb_not_called_on_hold_decision():
    """Mock pattern: asserts strict behavioral contract that HOLD action never triggers container migration."""
    xapp = ORANNearRTRICxApp()
    xapp.drl_agent = StubDRLAgent(forced_action=ACTION_HOLD)
    xapp.mbb_manager.execute_migration = MagicMock()

    telem = E2KPMTelemetry(
        rsrp_dbm=-72.0,
        sinr_db=21.0,
        is_los=True,
        queue_length=1,
        packet_arrival_rate_pps=4000.0,
        edge_cpu_utilization=0.30,
        candidate_cell_id="MEC_Node_06",
        candidate_edge_cpu_utilization=0.35,
    )
    outcome = xapp.handle_e2_indication(_sample_header(3), telem)
    assert outcome.action_type == "HOLD"
    xapp.mbb_manager.execute_migration.assert_not_called()


def test_fake_in_memory_store_records_closed_loop_outcomes():
    """Fake pattern: verifies end-to-end persistence of control outcomes in an in-memory store."""
    xapp = ORANNearRTRICxApp()
    xapp.drl_agent = StubDRLAgent(forced_action=ACTION_MIGRATE_EDGE_MBB)
    fake_store = FakeTelemetryStore()

    for seq in range(1, 4):
        telem = E2KPMTelemetry(
            rsrp_dbm=-95.0,
            sinr_db=7.0,
            is_los=False,
            queue_length=2,
            packet_arrival_rate_pps=5000.0,
            edge_cpu_utilization=0.50,
            candidate_cell_id="MEC_Node_08",
            candidate_edge_cpu_utilization=0.20,
        )
        fake_store.insert_outcome(xapp.handle_e2_indication(_sample_header(seq), telem))

    assert len(fake_store.records) == 3
    assert fake_store.count_by_action("MIGRATE_EDGE_MBB") == 3
    assert all(r["loss"] == 0 for r in fake_store.records)
