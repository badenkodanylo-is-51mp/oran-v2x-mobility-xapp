"""Tests for DRL migration agent and reactive baseline."""

import os
import sys
import time
import pytest
import numpy as np

if sys.platform == "win32":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from src.orchestrator.domain_models import PhysicalNode
from src.orchestrator.domain_models import VehicleState
from src.orchestrator.drl_migration_agent import (
    DRLMigrationAgent,
    DuelingDDQNNetwork,
    ReplayBuffer,
    DRLDecision,
    ThresholdA3ReactiveBaseline,
    ACTION_HOLD,
    ACTION_MIGRATE_EDGE_MBB,
    ACTION_OFFLOAD_CLOUD,
    ACTION_NAMES,
)


@pytest.fixture
def mock_nodes():
    """Generates two Edge MEC nodes and one Central Cloud node for testing."""
    node1 = PhysicalNode(
        id="MEC_Node_01",
        name="Tallinn Viru Edge",
        node_type="EDGE_MEC",
        vcpu_capacity=8.0,
        ram_capacity_gb=32.0,
        mu_service_rate_per_core=1200.0,
        idle_power_watts=80.0,
        max_power_watts=180.0,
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
        idle_power_watts=80.0,
        max_power_watts=180.0,
        latitude=59.4380,
        longitude=24.7580,
    )
    cloud = PhysicalNode(
        id="Central_Cloud_DC",
        name="Tallinn Cloud DC",
        node_type="CENTRAL_CLOUD",
        vcpu_capacity=128.0,
        ram_capacity_gb=256.0,
        mu_service_rate_per_core=2400.0,
        idle_power_watts=300.0,
        max_power_watts=800.0,
        latitude=59.4500,
        longitude=24.7900,
    )
    return {"MEC_Node_01": node1, "MEC_Node_02": node2, "Central_Cloud_DC": cloud}


@pytest.fixture
def sample_vehicle_state():
    return VehicleState(
        vehicle_id="CAV_01",
        step=50,
        time_s=5.0,
        x=150.0,
        y=100.0,
        z=1.5,
        speed_mps=15.0,
        heading_deg=45.0,
        serving_node_id="MEC_Node_01",
        rsrp_dbm=-82.5,
        sinr_db=14.2,
        is_los=True,
        path_loss_db=110.0,
        radio_latency_ms=0.125,
        cpm_bytes=150000,
        service_request_id="REQ_V2X_01",
    )


def test_dueling_ddqn_forward_and_aggregation():
    """Validates Dueling Q-network shapes, ReLU activation, and advantage mean-centering."""
    net = DuelingDDQNNetwork(state_dim=11, action_dim=3, hidden_dim=32, seed=10)
    state = np.random.randn(11).astype(np.float32)

    q_vals, cache = net.forward(state)
    assert q_vals.shape == (1, 3)
    assert "val" in cache and cache["val"].shape == (1, 1)
    assert "adv" in cache and cache["adv"].shape == (1, 3)

    # Verify Dueling aggregation formula mathematically: Q = V + (A - mean(A))
    expected_q = cache["val"] + (cache["adv"] - cache["adv_mean"])
    np.testing.assert_allclose(q_vals, expected_q, rtol=1e-5)


def test_sub_millisecond_inference_latency():
    """Validates that DRL decision inference takes strictly less than 1.0 ms (< 5.0 ms O-RAN bound)."""
    agent = DRLMigrationAgent(state_dim=11, action_dim=3, hidden_dim=64, seed=42)
    state = np.zeros(11, dtype=np.float32)

    # Warmup
    for _ in range(10):
        _ = agent.select_action(state, evaluate=True)

    latencies = []
    for _ in range(100):
        t0 = time.perf_counter()
        _ = agent.select_action(state, evaluate=True)
        latencies.append((time.perf_counter() - t0) * 1000.0)

    mean_latency_ms = float(np.mean(latencies))
    p99_latency_ms = float(np.percentile(latencies, 99))

    assert mean_latency_ms < 1.0, f"Mean latency {mean_latency_ms:.4f} ms exceeds 1.0 ms"
    assert p99_latency_ms < 5.0, f"p99 latency {p99_latency_ms:.4f} ms exceeds 5.0 ms O-RAN limit"


def test_replay_buffer_operations():
    """Validates experience replay push, capacity bounding, and uniform mini-batch sampling."""
    buf = ReplayBuffer(capacity=50, seed=42)
    state = np.zeros(11, dtype=np.float32)
    next_state = np.ones(11, dtype=np.float32)

    for i in range(75):
        buf.push(state, action=i % 3, reward=float(i), next_state=next_state, done=False)

    assert len(buf) == 50  # Bounded capacity

    states, actions, rewards, next_states, dones = buf.sample(16)
    assert states.shape == (16, 11)
    assert actions.shape == (16,)
    assert rewards.shape == (16,)
    assert next_states.shape == (16, 11)
    assert dones.shape == (16,)


def test_train_step_loss_convergence():
    """Validates backpropagation, gradient clipping, Adam parameter update, and loss decrease."""
    agent = DRLMigrationAgent(
        state_dim=11,
        action_dim=3,
        hidden_dim=32,
        batch_size=16,
        learning_rate=5e-3,
        seed=42
    )

    # Populate replay buffer with synthetic experiences
    s0 = np.random.randn(11).astype(np.float32)
    s1 = np.random.randn(11).astype(np.float32)
    for _ in range(50):
        agent.replay_buffer.push(s0, action=0, reward=5.0, next_state=s1, done=False)

    initial_loss = agent.train_step()
    assert initial_loss is not None
    assert initial_loss >= 0.0

    # Train for several iterations
    losses = [initial_loss]
    for _ in range(20):
        l = agent.train_step()
        if l is not None:
            losses.append(l)

    # Loss should decrease as network fits repeated transitions
    assert losses[-1] < losses[0]


def test_state_vector_building_and_bounds(mock_nodes, sample_vehicle_state):
    """Validates that state vector transforms physical values into normalized [-1, 1] or [0, 1] ranges."""
    agent = DRLMigrationAgent(seed=42)
    state_vec = agent.build_state_vector(
        vehicle_state=sample_vehicle_state,
        nodes_dict=mock_nodes,
        candidate_target_id="MEC_Node_02",
        velocity_vector=(12.0, 8.0),
        node_loads={"MEC_Node_01": 0.40, "MEC_Node_02": 0.20},
        node_waiting_times_ms={"MEC_Node_01": 0.15, "MEC_Node_02": 0.08},
    )

    arr = state_vec.to_numpy()
    assert len(arr) == 11
    # Check bounds
    assert -1.0 <= arr[0] <= 1.0  # p_x
    assert -1.0 <= arr[1] <= 1.0  # p_y
    assert -1.0 <= arr[2] <= 1.0  # v_x
    assert -1.0 <= arr[3] <= 1.0  # v_y
    assert arr[4] in (0.0, 1.0)   # is_los
    assert 0.0 <= arr[5] <= 1.0   # rsrp_curr
    assert 0.0 <= arr[6] <= 1.0   # rsrp_target
    assert 0.0 <= arr[7] <= 1.0   # rho_curr
    assert 0.0 <= arr[8] <= 1.0   # rho_target
    assert 0.0 <= arr[9] <= 1.0   # w_q_curr
    assert 0.0 <= arr[10] <= 1.0  # w_q_target


def test_reward_function_penalties():
    """Validates multi-objective reward formulation: SLA violations, migration costs, overload, NLoS."""
    agent = DRLMigrationAgent(seed=42)

    # Case 1: Ideal scenario (Hold, LoS, low latency, normal load)
    r_ideal = agent.compute_reward(
        action=ACTION_HOLD,
        e2e_latency_ms=0.5,
        is_los=True,
        target_rho=0.4,
        sla_threshold_ms=1.0,
    )
    assert r_ideal > 0.0

    # Case 2: SLA violation (latency > 1.0 ms)
    r_sla_violated = agent.compute_reward(
        action=ACTION_HOLD,
        e2e_latency_ms=1.5,
        is_los=True,
        target_rho=0.4,
        sla_threshold_ms=1.0,
    )
    assert r_sla_violated < r_ideal - 40.0  # omega1 = 50.0 penalty

    # Case 3: Unnecessary migration penalty
    r_mig = agent.compute_reward(
        action=ACTION_MIGRATE_EDGE_MBB,
        e2e_latency_ms=0.5,
        is_los=True,
        target_rho=0.4,
        sla_threshold_ms=1.0,
    )
    assert r_mig < r_ideal  # Suppresses ping-pong

    # Case 4: Target server overload beyond 85%
    r_overloaded = agent.compute_reward(
        action=ACTION_MIGRATE_EDGE_MBB,
        e2e_latency_ms=0.5,
        is_los=True,
        target_rho=0.95,
        sla_threshold_ms=1.0,
    )
    assert r_overloaded < r_mig


def test_evaluate_decision_output_structure(mock_nodes, sample_vehicle_state):
    """Validates that evaluate_decision returns a complete, typed DRLDecision structure."""
    agent = DRLMigrationAgent(seed=42)
    decision = agent.evaluate_decision(
        vehicle_state=sample_vehicle_state,
        nodes_dict=mock_nodes,
        candidate_target_id="MEC_Node_02",
        velocity_vector=(10.0, 5.0),
    )

    assert isinstance(decision, DRLDecision)
    assert decision.vehicle_id == "CAV_01"
    assert decision.action in (ACTION_HOLD, ACTION_MIGRATE_EDGE_MBB, ACTION_OFFLOAD_CLOUD)
    assert decision.action_name in ACTION_NAMES.values()
    assert len(decision.q_values) == 3
    assert decision.inference_time_ms >= 0.0
    assert decision.confidence_margin >= 0.0
    assert decision.estimated_e2e_latency_ms > 0.0


def test_save_and_load_weights(tmp_path):
    """Validates exact numerical reproduction of Q-values after saving and reloading JSON weights."""
    weight_file = os.path.join(str(tmp_path), "test_drl_weights.json")

    agent1 = DRLMigrationAgent(seed=42)
    test_state = np.array([0.1, -0.2, 0.3, 0.4, 1.0, 0.7, 0.8, 0.3, 0.2, 0.05, 0.02], dtype=np.float32)
    q1 = agent1.eval_net.predict_q(test_state)[0]

    agent1.save_weights(weight_file)
    assert os.path.exists(weight_file)

    agent2 = DRLMigrationAgent(seed=99)  # Different initial seed
    agent2.load_weights(weight_file)
    q2 = agent2.eval_net.predict_q(test_state)[0]

    np.testing.assert_allclose(q1, q2, rtol=1e-5, err_msg="Loaded weights did not reproduce identical Q-values")


def test_reactive_baseline_behavior(sample_vehicle_state):
    """Validates that ThresholdA3ReactiveBaseline behaves deterministically based on Event A3."""
    baseline = ThresholdA3ReactiveBaseline(hysteresis_db=3.0)

    # When no Event A3 triggered -> HOLD
    dec1 = baseline.evaluate_decision(
        vehicle_state=sample_vehicle_state,
        candidate_target_id="MEC_Node_02",
        has_a3_event=False,
    )
    assert dec1.action == ACTION_HOLD
    assert dec1.target_node_id is None

    # When Event A3 triggered -> MIGRATE_EDGE_MBB
    dec2 = baseline.evaluate_decision(
        vehicle_state=sample_vehicle_state,
        candidate_target_id="MEC_Node_02",
        has_a3_event=True,
    )
    assert dec2.action == ACTION_MIGRATE_EDGE_MBB
    assert dec2.target_node_id == "MEC_Node_02"
