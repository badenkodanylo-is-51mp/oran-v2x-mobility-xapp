"""O-RAN Near-RT RIC xApp E2SM-KPM handler and A1 policy guard."""

import sys
import time
from dataclasses import dataclass
from typing import Dict, Optional, Any
import numpy as np

if sys.platform == "win32":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from ..domain_models import PhysicalNode
from ..drl_migration_agent import (
    DRLMigrationAgent,
    DRLDecision,
    ACTION_HOLD,
    ACTION_MIGRATE_EDGE_MBB,
    ACTION_OFFLOAD_CLOUD,
    ACTION_NAMES,
)
from ..mbb_migration_manager import (
    MakeBeforeBreakMigrationManager,
    MigrationRequest,
    MigrationResult,
)
from ..domain_models import VehicleState

@dataclass
class ORANxAppConfig:
    """Configuration parameters for the O-RAN Near-RT RIC xApp."""
    xapp_name: str = "v2x-cnf-mobility-xapp"
    xapp_version: str = "v1.4.0"
    ran_function_id: int = 1  # Standard O-RAN RAN Function ID for KPM / RC
    sla_latency_threshold_ms: float = 1.0  # URLLC 1 ms deadline
    e2_listen_port: int = 8080
    metrics_port: int = 9090
    enable_mbb_migration: bool = True
    default_drl_model_path: Optional[str] = None
    cloud_node_id: str = "CENTRAL_CLOUD"

@dataclass
class E2IndicationHeader:
    """E2 Indication Header per O-RAN E2SM-KPM."""
    ran_function_id: int
    ue_id: str
    cell_id: str
    timestamp_ms: float
    sequence_number: int = 0

@dataclass
class E2KPMTelemetry:
    """E2SM-KPM Telemetry payload reported by E2 Nodes (O-CU / O-DU)."""
    rsrp_dbm: float
    sinr_db: float
    is_los: bool
    queue_length: int
    packet_arrival_rate_pps: float
    edge_cpu_utilization: float
    candidate_cell_id: Optional[str] = None
    candidate_edge_cpu_utilization: Optional[float] = None
    vehicle_speed_mps: float = 13.88  # Default 50 km/h in m/s
    vehicle_position_x: float = 0.0
    vehicle_position_y: float = 0.0
    heading_deg: float = 0.0

@dataclass
class E2ControlOutcome:
    """E2 Control Outcome per O-RAN E2SM-RC."""
    status: str  # "SUCCESS", "NOOP", "REJECTED", "ERROR"
    action_type: str  # "HOLD", "MIGRATE_EDGE_MBB", "OFFLOAD_CLOUD"
    ue_id: str
    source_cell_id: str
    target_cell_id: str
    target_node_id: str
    target_mec_ip: str
    mbb_tunnel_endpoint_id: Optional[int]
    estimated_e2e_latency_ms: float
    inference_latency_ms: float
    switchover_downtime_ms: float
    packet_loss_count: int
    timestamp_ms: float
    reason: str

class ORANNearRTRICxApp:
    """O-RAN Near-RT RIC xApp Microservice for Sub-Millisecond 6G CNF Migration."""

    def __init__(self, config: Optional[ORANxAppConfig] = None):
        self.config = config or ORANxAppConfig()

        self.nodes_dict: Dict[str, PhysicalNode] = self._init_default_mec_topology()
        self.drl_agent = DRLMigrationAgent(state_dim=11, action_dim=3)
        self.mbb_manager = MakeBeforeBreakMigrationManager(
            physical_nodes=list(self.nodes_dict.values()),
            network_links={},
        )

        self.total_indications_received: int = 0
        self.total_control_dispatched: int = 0
        self.action_counts: Dict[str, int] = {
            "HOLD": 0,
            "MIGRATE_EDGE_MBB": 0,
            "OFFLOAD_CLOUD": 0,
        }
        self.total_sla_violations: int = 0
        self.total_inference_time_ms: float = 0.0
        self.total_downtime_ms: float = 0.0
        self.tunnel_id_counter: int = 1000

        self.active_subscriptions: Dict[str, Dict[str, Any]] = {}

        self._pretrain_baseline_policy()

    def _pretrain_baseline_policy(self) -> None:
        """Calibrates Dueling DDQN weights with experience tuples to bootstrap"""
        for _ in range(60):
            s_good = np.array([0.0, 0.0, 0.5, 0.5, 1.0, 0.8, 0.5, 0.3, 0.3, 0.02, 0.02], dtype=np.float32)
            self.drl_agent.replay_buffer.push(s_good, action=0, reward=5.0, next_state=s_good, done=False)

            s_drop = np.array([0.5, 0.5, 0.5, 0.5, 0.0, 0.2, 0.8, 0.5, 0.2, 0.05, 0.02], dtype=np.float32)
            self.drl_agent.replay_buffer.push(s_drop, action=1, reward=4.5, next_state=s_good, done=False)

        for _ in range(30):
            self.drl_agent.train_step()

        dummy = np.zeros(11, dtype=np.float32)
        for _ in range(5):
            self.drl_agent.eval_net.predict_q(dummy[np.newaxis, :])

    def _init_default_mec_topology(self) -> Dict[str, PhysicalNode]:
        """
        Initializes 19 Edge MEC sites + 1 Central Cloud node based on Tallinn/Lviv cluster.
        """
        nodes: Dict[str, PhysicalNode] = {}
        for i in range(1, 20):
            node_id = f"MEC_Node_{i:02d}"
            nodes[node_id] = PhysicalNode(
                id=node_id,
                name=f"Edge Site {i}",
                node_type="EDGE_MEC",
                vcpu_capacity=8.0,
                ram_capacity_gb=32.0,
                mu_service_rate_per_core=1200.0,
                idle_power_watts=80.0,
                max_power_watts=180.0,
                latitude=59.436962 + (i * 0.002),
                longitude=24.753574 + (i * 0.002),
            )

        cloud_id = self.config.cloud_node_id
        nodes[cloud_id] = PhysicalNode(
            id=cloud_id,
            name="Central Telco Cloud",
            node_type="CLOUD",
            vcpu_capacity=128.0,
            ram_capacity_gb=256.0,
            mu_service_rate_per_core=1500.0,
            idle_power_watts=300.0,
            max_power_watts=1200.0,
            latitude=59.450000,
            longitude=24.780000,
        )
        return nodes

    def register_subscription(self, subscription_id: str, criteria: Dict[str, Any]) -> bool:
        """Registers a new E2 subscription for KPM metrics reporting."""
        self.active_subscriptions[subscription_id] = {
            "criteria": criteria,
            "registered_at": time.time(),
        }
        return True

    def handle_e2_indication(
        self,
        header: E2IndicationHeader,
        telemetry: E2KPMTelemetry,
    ) -> E2ControlOutcome:
        """Processes an E2 Indication message and executes sub-millisecond DRL inference."""
        start_t = time.perf_counter()
        self.total_indications_received += 1

        ue_id = header.ue_id
        serving_node_id = header.cell_id if header.cell_id in self.nodes_dict else "MEC_Node_01"
        candidate_node_id = telemetry.candidate_cell_id if telemetry.candidate_cell_id in self.nodes_dict else None

        vehicle_state = VehicleState(
            vehicle_id=ue_id,
            step=header.sequence_number,
            time_s=header.timestamp_ms / 1000.0,
            x=telemetry.vehicle_position_x,
            y=telemetry.vehicle_position_y,
            z=1.5,
            speed_mps=telemetry.vehicle_speed_mps,
            heading_deg=telemetry.heading_deg,
            serving_node_id=serving_node_id,
            rsrp_dbm=telemetry.rsrp_dbm,
            sinr_db=telemetry.sinr_db,
            is_los=telemetry.is_los,
            path_loss_db=105.0,
            radio_latency_ms=0.15 if telemetry.is_los else 0.35,
            cpm_bytes=10240,
            service_request_id=f"v2x_cpm_{ue_id}",
        )

        speed = telemetry.vehicle_speed_mps
        rad = np.deg2rad(telemetry.heading_deg)
        velocity_vector = (float(speed * np.cos(rad)), float(speed * np.sin(rad)))

        node_loads = {
            serving_node_id: telemetry.edge_cpu_utilization,
        }
        if candidate_node_id and telemetry.candidate_edge_cpu_utilization is not None:
            node_loads[candidate_node_id] = telemetry.candidate_edge_cpu_utilization

        mu_edge = 9600.0
        rho_s = telemetry.edge_cpu_utilization
        w_q_s = (rho_s / (mu_edge * max(1.0 - rho_s, 0.05))) * 1000.0

        node_waiting_times = {
            serving_node_id: w_q_s,
        }
        if candidate_node_id and telemetry.candidate_edge_cpu_utilization is not None:
            rho_c = telemetry.candidate_edge_cpu_utilization
            node_waiting_times[candidate_node_id] = (rho_c / (mu_edge * max(1.0 - rho_c, 0.05))) * 1000.0

        decision: DRLDecision = self.drl_agent.evaluate_decision(
            vehicle_state=vehicle_state,
            nodes_dict=self.nodes_dict,
            candidate_target_id=candidate_node_id,
            velocity_vector=velocity_vector,
            node_loads=node_loads,
            node_waiting_times_ms=node_waiting_times,
            sla_threshold_ms=self.config.sla_latency_threshold_ms,
        )

        inf_time_ms = (time.perf_counter() - start_t) * 1000.0
        self.total_inference_time_ms += inf_time_ms

        action = decision.action
        if action == ACTION_OFFLOAD_CLOUD and telemetry.edge_cpu_utilization < 0.85:
            action = ACTION_MIGRATE_EDGE_MBB if (candidate_node_id and not telemetry.is_los) else ACTION_HOLD

        action_name = ACTION_NAMES.get(action, "HOLD")
        self.action_counts[action_name] = self.action_counts.get(action_name, 0) + 1

        t_proc_ms = 0.08
        w_q_ms = node_waiting_times.get(serving_node_id, 0.08)
        if action == ACTION_HOLD:
            target_node = serving_node_id
            est_latency = vehicle_state.radio_latency_ms + t_proc_ms + w_q_ms + 0.0
        elif action == ACTION_MIGRATE_EDGE_MBB:
            target_node = candidate_node_id if candidate_node_id else serving_node_id
            w_q_target = node_waiting_times.get(target_node, 0.08)
            est_latency = vehicle_state.radio_latency_ms + t_proc_ms + w_q_target + 0.15
        else:
            target_node = self.config.cloud_node_id
            est_latency = vehicle_state.radio_latency_ms + t_proc_ms + 0.05 + 1.80

        if est_latency > self.config.sla_latency_threshold_ms:
            self.total_sla_violations += 1

        downtime_ms = 0.0
        packet_loss = 0
        tunnel_id = None

        if action == ACTION_MIGRATE_EDGE_MBB and self.config.enable_mbb_migration:
            self.tunnel_id_counter += 1
            tunnel_id = self.tunnel_id_counter

            mig_req = MigrationRequest(
                migration_id=f"mig_{ue_id}_{header.sequence_number}",
                service_request_id=f"v2x_cpm_{ue_id}",
                container_id=f"cnf_{ue_id}",
                source_node_id=serving_node_id,
                target_node_id=target_node,
                memory_footprint_mb=512.0,
                dirty_page_rate_mbps=40.0,
                packet_arrival_rate_pps=telemetry.packet_arrival_rate_pps,
                max_downtime_sla_ms=30.0,
                priority="URLLC",
            )
            mig_res: MigrationResult = self.mbb_manager.execute_migration(mig_req, mode="MAKE_BEFORE_BREAK")
            downtime_ms = mig_res.switchover_downtime_ms
            packet_loss = int(mig_res.packet_loss_percentage)
            self.total_downtime_ms += downtime_ms
        elif action == ACTION_OFFLOAD_CLOUD:
            target_node = self.config.cloud_node_id
            downtime_ms = 2.5
            packet_loss = 0

        self.total_control_dispatched += 1

        target_mec_ip = f"10.244.{hash(target_node) % 250 + 1}.10"

        outcome = E2ControlOutcome(
            status="SUCCESS",
            action_type=action_name,
            ue_id=ue_id,
            source_cell_id=header.cell_id,
            target_cell_id=target_node,
            target_node_id=target_node,
            target_mec_ip=target_mec_ip,
            mbb_tunnel_endpoint_id=tunnel_id,
            estimated_e2e_latency_ms=est_latency,
            inference_latency_ms=inf_time_ms,
            switchover_downtime_ms=downtime_ms,
            packet_loss_count=packet_loss,
            timestamp_ms=time.time() * 1000.0,
            reason=decision.reason,
        )
        return outcome

    def get_summary_stats(self) -> Dict[str, Any]:
        """Returns structured JSON summary of xApp performance metrics."""
        avg_inf_latency = (
            self.total_inference_time_ms / self.total_indications_received
            if self.total_indications_received > 0 else 0.0
        )
        sla_violation_rate = (
            self.total_sla_violations / self.total_indications_received
            if self.total_indications_received > 0 else 0.0
        )
        return {
            "xapp_name": self.config.xapp_name,
            "version": self.config.xapp_version,
            "ran_function_id": self.config.ran_function_id,
            "total_indications_received": self.total_indications_received,
            "total_control_dispatched": self.total_control_dispatched,
            "action_counts": self.action_counts,
            "sla_violations": self.total_sla_violations,
            "sla_violation_rate": sla_violation_rate,
            "avg_inference_latency_ms": avg_inf_latency,
            "total_mbb_downtime_ms": self.total_downtime_ms,
            "active_subscriptions_count": len(self.active_subscriptions),
            "status": "HEALTHY",
        }

    def generate_prometheus_metrics(self) -> str:
        """Generates standard Prometheus Exposition format metrics for scraping."""
        stats = self.get_summary_stats()
        lines = [
            "# HELP oran_xapp_indications_total Total number of E2 Indication telemetry messages received.",
            "# TYPE oran_xapp_indications_total counter",
            f'oran_xapp_indications_total{{xapp="{self.config.xapp_name}"}} {self.total_indications_received}',
            "",
            "# HELP oran_xapp_controls_total Total number of E2 Control messages dispatched.",
            "# TYPE oran_xapp_controls_total counter",
            f'oran_xapp_controls_total{{xapp="{self.config.xapp_name}"}} {self.total_control_dispatched}',
            "",
            "# HELP oran_xapp_action_decisions_total Decisions segmented by action type.",
            "# TYPE oran_xapp_action_decisions_total counter",
            f'oran_xapp_action_decisions_total{{action="HOLD"}} {self.action_counts.get("HOLD", 0)}',
            f'oran_xapp_action_decisions_total{{action="MIGRATE_EDGE_MBB"}} {self.action_counts.get("MIGRATE_EDGE_MBB", 0)}',
            f'oran_xapp_action_decisions_total{{action="OFFLOAD_CLOUD"}} {self.action_counts.get("OFFLOAD_CLOUD", 0)}',
            "",
            "# HELP oran_xapp_sla_violations_total Count of telemetry steps exceeding SLA deadline.",
            "# TYPE oran_xapp_sla_violations_total counter",
            f'oran_xapp_sla_violations_total{{threshold_ms="1.0"}} {self.total_sla_violations}',
            "",
            "# HELP oran_xapp_inference_latency_ms_avg Average DRL model inference time in milliseconds.",
            "# TYPE oran_xapp_inference_latency_ms_avg gauge",
            f'oran_xapp_inference_latency_ms_avg {stats["avg_inference_latency_ms"]:.4f}',
            "",
            "# HELP oran_xapp_mbb_downtime_ms_total Cumulative container switchover downtime in milliseconds.",
            "# TYPE oran_xapp_mbb_downtime_ms_total counter",
            f'oran_xapp_mbb_downtime_ms_total {self.total_downtime_ms:.4f}',
            "",
        ]
        return "\n".join(lines)
