"""Dueling Double DQN agent for proactive CNF migration."""

import os
import sys
import math
import time
import json
from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional
from collections import deque
import numpy as np

if sys.platform == "win32":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from .domain_models import PhysicalNode, VehicleState

ACTION_HOLD: int = 0
ACTION_MIGRATE_EDGE_MBB: int = 1
ACTION_OFFLOAD_CLOUD: int = 2

ACTION_NAMES: Dict[int, str] = {
    ACTION_HOLD: "HOLD",
    ACTION_MIGRATE_EDGE_MBB: "MIGRATE_EDGE_MBB",
    ACTION_OFFLOAD_CLOUD: "OFFLOAD_CLOUD",
}

@dataclass
class DRLStateVector:
    """Normalized 11-dimensional state vector for O-RAN Near-RT RIC inference (Section 5.2)."""
    p_ue_x_norm: float      # Relative X coordinate [-2500, 2500] -> [-1.0, 1.0]
    p_ue_y_norm: float      # Relative Y coordinate [-2500, 2500] -> [-1.0, 1.0]
    v_ue_x_norm: float      # Velocity X component [-30, 30] m/s -> [-1.0, 1.0]
    v_ue_y_norm: float      # Velocity Y component [-30, 30] m/s -> [-1.0, 1.0]
    is_los: float           # Binary LoS flag: 1.0 for LoS, 0.0 for NLoS
    rsrp_curr_norm: float   # Serving cell RSRP: [-140, -40] dBm -> [0.0, 1.0]
    rsrp_target_norm: float # Candidate target RSRP: [-140, -40] dBm -> [0.0, 1.0]
    rho_curr: float         # Current Edge server CPU utilization [0.0, 1.0]
    rho_target: float       # Candidate target Edge server CPU utilization [0.0, 1.0]
    w_q_curr_ms_norm: float # Current M/M/1 queue waiting time [0, 5 ms] -> [0.0, 1.0]
    w_q_target_ms_norm: float # Candidate target M/M/1 queue waiting time [0, 5 ms] -> [0.0, 1.0]

    def to_numpy(self) -> np.ndarray:
        """Converts state vector to a 1D float32 NumPy array."""
        return np.array([
            self.p_ue_x_norm,
            self.p_ue_y_norm,
            self.v_ue_x_norm,
            self.v_ue_y_norm,
            self.is_los,
            self.rsrp_curr_norm,
            self.rsrp_target_norm,
            self.rho_curr,
            self.rho_target,
            self.w_q_curr_ms_norm,
            self.w_q_target_ms_norm,
        ], dtype=np.float32)

@dataclass
class DRLDecision:
    """Detailed output of a DRL migration inference step."""
    vehicle_id: str
    service_request_id: str
    step: int
    time_s: float
    action: int
    action_name: str
    source_node_id: str
    target_node_id: Optional[str]
    q_values: List[float]
    confidence_margin: float
    inference_time_ms: float
    is_los: bool
    estimated_e2e_latency_ms: float
    reward: float
    reason: str

@dataclass
class Transition:
    """Experience replay tuple."""
    state: np.ndarray
    action: int
    reward: float
    next_state: np.ndarray
    done: bool

class ReplayBuffer:
    """Fixed-capacity ring buffer for experience replay sampling."""

    def __init__(self, capacity: int = 10000, seed: int = 42):
        self.capacity = capacity
        self.buffer = deque(maxlen=capacity)
        self.rng = np.random.default_rng(seed)

    def push(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool):
        self.buffer.append(Transition(state, action, reward, next_state, done))

    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        indices = self.rng.choice(len(self.buffer), size=batch_size, replace=False)
        states = np.array([self.buffer[i].state for i in indices], dtype=np.float32)
        actions = np.array([self.buffer[i].action for i in indices], dtype=np.int64)
        rewards = np.array([self.buffer[i].reward for i in indices], dtype=np.float32)
        next_states = np.array([self.buffer[i].next_state for i in indices], dtype=np.float32)
        dones = np.array([self.buffer[i].done for i in indices], dtype=np.float32)
        return states, actions, rewards, next_states, dones

    def __len__(self) -> int:
        return len(self.buffer)

class DuelingDDQNNetwork:
    """Vectorized NumPy Dueling Double Deep Q-Network."""

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 3,
        hidden_dim: int = 64,
        learning_rate: float = 1e-3,
        seed: int = 42,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dim = hidden_dim
        self.lr = learning_rate
        self.rng = np.random.default_rng(seed)

        self.W1 = self.rng.normal(0.0, np.sqrt(2.0 / state_dim), (state_dim, hidden_dim)).astype(np.float32)
        self.b1 = np.zeros(hidden_dim, dtype=np.float32)

        self.W2 = self.rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, hidden_dim)).astype(np.float32)
        self.b2 = np.zeros(hidden_dim, dtype=np.float32)

        self.W_val = self.rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, 1)).astype(np.float32)
        self.b_val = np.zeros(1, dtype=np.float32)

        self.W_adv = self.rng.normal(0.0, np.sqrt(2.0 / hidden_dim), (hidden_dim, action_dim)).astype(np.float32)
        self.b_adv = np.zeros(action_dim, dtype=np.float32)

        self.params = [self.W1, self.b1, self.W2, self.b2, self.W_val, self.b_val, self.W_adv, self.b_adv]
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.beta1 = 0.9
        self.beta2 = 0.999
        self.eps = 1e-8
        self.t = 0

    def forward(self, state: np.ndarray) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
        """Forward propagation through Dueling architecture."""
        if state.ndim == 1:
            X = state[np.newaxis, :]
        else:
            X = state

        Z1 = X @ self.W1 + self.b1
        H1 = np.maximum(0.0, Z1)  # ReLU

        Z2 = H1 @ self.W2 + self.b2
        H2 = np.maximum(0.0, Z2)  # ReLU

        val = H2 @ self.W_val + self.b_val                      # (N, 1)
        adv = H2 @ self.W_adv + self.b_adv                      # (N, action_dim)
        adv_mean = np.mean(adv, axis=1, keepdims=True)          # (N, 1)

        Q = val + (adv - adv_mean)

        cache = {
            "X": X, "Z1": Z1, "H1": H1,
            "Z2": Z2, "H2": H2,
            "val": val, "adv": adv, "adv_mean": adv_mean,
        }
        return Q, cache

    def predict_q(self, state: np.ndarray) -> np.ndarray:
        """Inference only (without caching for backprop)."""
        if state.ndim == 1:
            X = state[np.newaxis, :]
        else:
            X = state

        H1 = np.maximum(0.0, X @ self.W1 + self.b1)
        H2 = np.maximum(0.0, H1 @ self.W2 + self.b2)
        val = H2 @ self.W_val + self.b_val
        adv = H2 @ self.W_adv + self.b_adv
        adv_mean = np.mean(adv, axis=1, keepdims=True)
        return val + (adv - adv_mean)

    def train_step(self, states: np.ndarray, actions: np.ndarray, target_q: np.ndarray) -> float:
        """Performs one backpropagation step using Adam optimizer."""
        N = states.shape[0]
        Q_pred, cache = self.forward(states)

        dQ = np.zeros_like(Q_pred)
        for i in range(N):
            a_idx = actions[i]
            dQ[i, a_idx] = (Q_pred[i, a_idx] - target_q[i]) / N

        loss = float(np.sum((Q_pred[np.arange(N), actions] - target_q) ** 2) / N)

        dval = np.sum(dQ, axis=1, keepdims=True)  # (N, 1)
        dadv = dQ - (1.0 / self.action_dim) * np.sum(dQ, axis=1, keepdims=True)  # (N, action_dim)

        H2 = cache["H2"]
        dW_val = H2.T @ dval
        db_val = np.sum(dval, axis=0)

        dW_adv = H2.T @ dadv
        db_adv = np.sum(dadv, axis=0)

        dH2 = dval @ self.W_val.T + dadv @ self.W_adv.T
        dZ2 = dH2 * (cache["Z2"] > 0.0)

        H1 = cache["H1"]
        dW2 = H1.T @ dZ2
        db2 = np.sum(dZ2, axis=0)

        dH1 = dZ2 @ self.W2.T
        dZ1 = dH1 * (cache["Z1"] > 0.0)

        X = cache["X"]
        dW1 = X.T @ dZ1
        db1 = np.sum(dZ1, axis=0)

        grads = [dW1, db1, dW2, db2, dW_val, db_val, dW_adv, db_adv]

        self.t += 1
        lr_t = self.lr * (math.sqrt(1.0 - self.beta2 ** self.t) / (1.0 - self.beta1 ** self.t))

        for i, (p, g) in enumerate(zip(self.params, grads)):
            np.clip(g, -5.0, 5.0, out=g)
            self.m[i] = self.beta1 * self.m[i] + (1.0 - self.beta1) * g
            self.v[i] = self.beta2 * self.v[i] + (1.0 - self.beta2) * (g * g)
            p -= lr_t * self.m[i] / (np.sqrt(self.v[i]) + self.eps)

        return loss

    def copy_weights_from(self, source_net: "DuelingDDQNNetwork", tau: float = 1.0):
        """Copies or soft-updates weights from another network."""
        if tau >= 1.0:
            for p_dst, p_src in zip(self.params, source_net.params):
                np.copyto(p_dst, p_src)
        else:
            for p_dst, p_src in zip(self.params, source_net.params):
                p_dst *= (1.0 - tau)
                p_dst += tau * p_src

class DRLMigrationAgent:
    """O-RAN Near-RT RIC DRL Migration Agent."""

    def __init__(
        self,
        state_dim: int = 11,
        action_dim: int = 3,
        hidden_dim: int = 64,
        learning_rate: float = 1e-3,
        gamma: float = 0.95,
        tau: float = 0.005,
        batch_size: int = 64,
        replay_capacity: int = 10000,
        epsilon_start: float = 1.0,
        epsilon_min: float = 0.05,
        epsilon_decay: float = 0.995,
        seed: int = 42,
    ):
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.tau = tau
        self.batch_size = batch_size
        self.epsilon = epsilon_start
        self.epsilon_min = epsilon_min
        self.epsilon_decay = epsilon_decay
        self.seed = seed
        self.rng = np.random.default_rng(seed)

        self.eval_net = DuelingDDQNNetwork(state_dim, action_dim, hidden_dim, learning_rate, seed=seed)
        self.target_net = DuelingDDQNNetwork(state_dim, action_dim, hidden_dim, learning_rate, seed=seed + 1)
        self.target_net.copy_weights_from(self.eval_net, tau=1.0)

        self.replay_buffer = ReplayBuffer(capacity=replay_capacity, seed=seed)

        self.training_steps: int = 0
        self.last_loss: float = 0.0

    def select_action(self, state: np.ndarray, evaluate: bool = False) -> Tuple[int, np.ndarray, float]:
        """Selects action using epsilon-greedy strategy."""
        t0 = time.perf_counter()
        q_values = self.eval_net.predict_q(state)[0]
        inference_time_ms = (time.perf_counter() - t0) * 1000.0

        if not evaluate and self.rng.random() < self.epsilon:
            action = int(self.rng.integers(0, self.action_dim))
        else:
            action = int(np.argmax(q_values))

        return action, q_values, inference_time_ms

    def build_state_vector(
        self,
        vehicle_state: VehicleState,
        nodes_dict: Dict[str, PhysicalNode],
        candidate_target_id: Optional[str],
        velocity_vector: Tuple[float, float] = (0.0, 0.0),
        node_loads: Optional[Dict[str, float]] = None,
        node_waiting_times_ms: Optional[Dict[str, float]] = None,
    ) -> DRLStateVector:
        """
        Transforms raw simulation metrics into normalized 11-dimensional state vector.
        """
        p_x_norm = float(np.clip(vehicle_state.x / 2500.0, -1.0, 1.0))
        p_y_norm = float(np.clip(vehicle_state.y / 2500.0, -1.0, 1.0))

        v_x, v_y = velocity_vector
        v_x_norm = float(np.clip(v_x / 30.0, -1.0, 1.0))
        v_y_norm = float(np.clip(v_y / 30.0, -1.0, 1.0))

        is_los_val = 1.0 if vehicle_state.is_los else 0.0

        rsrp_curr_norm = float(np.clip((vehicle_state.rsrp_dbm + 140.0) / 100.0, 0.0, 1.0))

        serving_node_id = vehicle_state.serving_node_id
        target_node_id = candidate_target_id if candidate_target_id else serving_node_id

        if candidate_target_id and candidate_target_id in nodes_dict:
            target_node = nodes_dict[candidate_target_id]
            tx = getattr(target_node, "x_coord", None)
            ty = getattr(target_node, "y_coord", None)
            if tx is None or ty is None:
                lat = getattr(target_node, "latitude", 59.436962)
                lon = getattr(target_node, "longitude", 24.753574)
                tx = (lon - 24.753574) * 64450.0
                ty = (lat - 59.436962) * 111320.0
            dx = vehicle_state.x - tx
            dy = vehicle_state.y - ty
            d_2d = max(1.0, math.sqrt(dx * dx + dy * dy))
            d_3d = math.sqrt(d_2d * d_2d + (25.0 - 1.5) ** 2)
            pl_target = 32.4 + 21.0 * math.log10(d_3d) + 20.0 * math.log10(7.05)
            rsrp_target_dbm = 61.0 - pl_target  # EIRP 61 dBm
            rsrp_target_norm = float(np.clip((rsrp_target_dbm + 140.0) / 100.0, 0.0, 1.0))
        else:
            rsrp_target_norm = rsrp_curr_norm

        if node_loads:
            rho_curr = float(np.clip(node_loads.get(serving_node_id, 0.20), 0.0, 1.0))
            rho_target = float(np.clip(node_loads.get(target_node_id, 0.20), 0.0, 1.0))
        else:
            rho_curr = 0.25
            rho_target = 0.25

        if node_waiting_times_ms:
            w_q_curr = float(np.clip(node_waiting_times_ms.get(serving_node_id, 0.10) / 5.0, 0.0, 1.0))
            w_q_target = float(np.clip(node_waiting_times_ms.get(target_node_id, 0.10) / 5.0, 0.0, 1.0))
        else:
            w_q_curr = 0.05
            w_q_target = 0.05

        return DRLStateVector(
            p_ue_x_norm=p_x_norm,
            p_ue_y_norm=p_y_norm,
            v_ue_x_norm=v_x_norm,
            v_ue_y_norm=v_y_norm,
            is_los=is_los_val,
            rsrp_curr_norm=rsrp_curr_norm,
            rsrp_target_norm=rsrp_target_norm,
            rho_curr=rho_curr,
            rho_target=rho_target,
            w_q_curr_ms_norm=w_q_curr,
            w_q_target_ms_norm=w_q_target,
        )

    def compute_reward(
        self,
        action: int,
        e2e_latency_ms: float,
        is_los: bool,
        target_rho: float,
        sla_threshold_ms: float = 1.0,
        omega1_sla: float = 50.0,
        omega2_mig_cost: float = 5.0,
        omega3_overload: float = 20.0,
        omega4_nlos: float = 15.0,
    ) -> float:
        """Computes formal multi-objective reward per Section 5.5:"""
        sla_violation = 1.0 if e2e_latency_ms > sla_threshold_ms else 0.0
        penalty_sla = omega1_sla * sla_violation

        if action == ACTION_MIGRATE_EDGE_MBB:
            mig_cost = 1.0
        elif action == ACTION_OFFLOAD_CLOUD:
            mig_cost = 1.5
        else:
            mig_cost = 0.0
        penalty_mig = omega2_mig_cost * mig_cost

        overload = max(0.0, target_rho - 0.85)
        penalty_overload = omega3_overload * overload

        nlos_penalty = omega4_nlos * (0.0 if is_los else 1.0)

        base_reward = max(0.0, 5.0 * (1.0 - (e2e_latency_ms / sla_threshold_ms)))

        reward = base_reward - (penalty_sla + penalty_mig + penalty_overload + nlos_penalty)
        return float(reward)

    def train_step(self) -> Optional[float]:
        """
        Executes one Double DQN training iteration with soft target network update.
        """
        if len(self.replay_buffer) < self.batch_size:
            return None

        states, actions, rewards, next_states, dones = self.replay_buffer.sample(self.batch_size)

        next_q_eval = self.eval_net.predict_q(next_states)
        best_next_actions = np.argmax(next_q_eval, axis=1)

        next_q_target = self.target_net.predict_q(next_states)
        target_q_values = rewards + (1.0 - dones) * self.gamma * next_q_target[np.arange(self.batch_size), best_next_actions]

        loss = self.eval_net.train_step(states, actions, target_q_values)
        self.last_loss = loss
        self.training_steps += 1

        self.target_net.copy_weights_from(self.eval_net, tau=self.tau)

        self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)

        return loss

    def evaluate_decision(
        self,
        vehicle_state: VehicleState,
        nodes_dict: Dict[str, PhysicalNode],
        candidate_target_id: Optional[str],
        velocity_vector: Tuple[float, float] = (0.0, 0.0),
        node_loads: Optional[Dict[str, float]] = None,
        node_waiting_times_ms: Optional[Dict[str, float]] = None,
        sla_threshold_ms: float = 1.0,
    ) -> DRLDecision:
        """
        Performs full inference for a vehicle step, mapping state to migration action.
        """
        state_vec = self.build_state_vector(
            vehicle_state, nodes_dict, candidate_target_id,
            velocity_vector, node_loads, node_waiting_times_ms
        )
        state_arr = state_vec.to_numpy()

        action, q_vals, inf_ms = self.select_action(state_arr, evaluate=True)
        sorted_q = np.sort(q_vals)
        confidence_margin = float(sorted_q[-1] - sorted_q[-2]) if len(sorted_q) >= 2 else 0.0

        serving_id = vehicle_state.serving_node_id
        target_id = candidate_target_id if candidate_target_id else serving_id

        if action == ACTION_HOLD:
            target_host = serving_id
            target_rho = state_vec.rho_curr
            est_link_latency = 0.0
            reason = "Hold current placement; RSRP and server load within acceptable SLA thresholds."
        elif action == ACTION_MIGRATE_EDGE_MBB:
            target_host = target_id
            target_rho = state_vec.rho_target
            est_link_latency = 0.15  # Fiber inter-MEC mesh link (Option 7 fronthaul/mesh)
            reason = f"Proactive Make-Before-Break migration to edge node {target_id}."
        else:  # OFFLOAD_CLOUD
            target_host = "Central_Cloud_DC"
            target_rho = 0.10
            est_link_latency = 1.80  # Edge-to-Cloud transit delay
            reason = "Offload non-critical or congested session to Central Cloud DC."

        w_q_ms = state_vec.w_q_curr_ms_norm * 5.0 if action == ACTION_HOLD else state_vec.w_q_target_ms_norm * 5.0
        t_proc_ms = 0.20  # 200 us processing on 8 vCPU
        e2e_latency = vehicle_state.radio_latency_ms + t_proc_ms + w_q_ms + est_link_latency

        reward = self.compute_reward(
            action=action,
            e2e_latency_ms=e2e_latency,
            is_los=vehicle_state.is_los,
            target_rho=target_rho,
            sla_threshold_ms=sla_threshold_ms,
        )

        return DRLDecision(
            vehicle_id=vehicle_state.vehicle_id,
            service_request_id=vehicle_state.service_request_id,
            step=vehicle_state.step,
            time_s=vehicle_state.time_s,
            action=action,
            action_name=ACTION_NAMES[action],
            source_node_id=serving_id,
            target_node_id=target_host if action != ACTION_HOLD else None,
            q_values=[float(q) for q in q_vals],
            confidence_margin=confidence_margin,
            inference_time_ms=inf_ms,
            is_los=vehicle_state.is_los,
            estimated_e2e_latency_ms=e2e_latency,
            reward=reward,
            reason=reason,
        )

    def save_weights(self, filepath: str):
        """Saves network weights to a lightweight JSON file."""
        os.makedirs(os.path.dirname(os.path.abspath(filepath)), exist_ok=True)
        data = {
            "state_dim": self.state_dim,
            "action_dim": self.action_dim,
            "hidden_dim": self.eval_net.hidden_dim,
            "training_steps": self.training_steps,
            "epsilon": self.epsilon,
            "weights": {
                "W1": self.eval_net.W1.tolist(),
                "b1": self.eval_net.b1.tolist(),
                "W2": self.eval_net.W2.tolist(),
                "b2": self.eval_net.b2.tolist(),
                "W_val": self.eval_net.W_val.tolist(),
                "b_val": self.eval_net.b_val.tolist(),
                "W_adv": self.eval_net.W_adv.tolist(),
                "b_adv": self.eval_net.b_adv.tolist(),
            }
        }
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(data, f)

    def load_weights(self, filepath: str):
        """Loads network weights from JSON file."""
        if not os.path.exists(filepath):
            raise FileNotFoundError(f"Weight file not found: {filepath}")
        with open(filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        w = data["weights"]
        self.eval_net.W1 = np.array(w["W1"], dtype=np.float32)
        self.eval_net.b1 = np.array(w["b1"], dtype=np.float32)
        self.eval_net.W2 = np.array(w["W2"], dtype=np.float32)
        self.eval_net.b2 = np.array(w["b2"], dtype=np.float32)
        self.eval_net.W_val = np.array(w["W_val"], dtype=np.float32)
        self.eval_net.b_val = np.array(w["b_val"], dtype=np.float32)
        self.eval_net.W_adv = np.array(w["W_adv"], dtype=np.float32)
        self.eval_net.b_adv = np.array(w["b_adv"], dtype=np.float32)

        self.target_net.copy_weights_from(self.eval_net, tau=1.0)
        self.training_steps = data.get("training_steps", 0)
        self.epsilon = data.get("epsilon", self.epsilon_min)

class ThresholdA3ReactiveBaseline:
    """Standard Reactive 3GPP Event A3 Handover & Migration Baseline."""

    def __init__(self, hysteresis_db: float = 3.0, time_to_trigger_s: float = 0.1):
        self.hysteresis_db = hysteresis_db
        self.time_to_trigger_s = time_to_trigger_s

    def evaluate_decision(
        self,
        vehicle_state: VehicleState,
        candidate_target_id: Optional[str],
        has_a3_event: bool,
    ) -> DRLDecision:
        t0 = time.perf_counter()
        serving_id = vehicle_state.serving_node_id

        if has_a3_event and candidate_target_id and candidate_target_id != serving_id:
            action = ACTION_MIGRATE_EDGE_MBB
            target_id = candidate_target_id
            reason = f"Reactive Event A3 trigger to target node {candidate_target_id}."
        else:
            action = ACTION_HOLD
            target_id = None
            reason = "Hold current cell; no Event A3 triggered."

        inf_ms = (time.perf_counter() - t0) * 1000.0
        return DRLDecision(
            vehicle_id=vehicle_state.vehicle_id,
            service_request_id=vehicle_state.service_request_id,
            step=vehicle_state.step,
            time_s=vehicle_state.time_s,
            action=action,
            action_name=ACTION_NAMES[action],
            source_node_id=serving_id,
            target_node_id=target_id,
            q_values=[0.0, 0.0, 0.0],
            confidence_margin=0.0,
            inference_time_ms=inf_ms,
            is_los=vehicle_state.is_los,
            estimated_e2e_latency_ms=vehicle_state.radio_latency_ms + 0.35,
            reward=0.0,
            reason=reason,
        )
