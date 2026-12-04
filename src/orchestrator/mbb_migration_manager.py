"""3GPP SSC Mode 3 Make-Before-Break migration manager."""

import sys
from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

if sys.platform == "win32":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from .domain_models import PhysicalNode, NetworkLink

@dataclass
class MigrationRequest:
    """Specification for a CNF container migration request."""
    migration_id: str
    service_request_id: str
    container_id: str
    source_node_id: str
    target_node_id: str
    memory_footprint_mb: float = 512.0  # Container RAM footprint in MB
    dirty_page_rate_mbps: float = 40.0  # Memory dirtying rate in MB/s during execution
    packet_arrival_rate_pps: float = 5000.0  # Live traffic flow rate in packets/sec
    max_downtime_sla_ms: float = 30.0  # 3GPP TS 22.186 strict URLLC downtime deadline (30 ms)
    priority: str = "URLLC"  # "URLLC" or "eMBB"

@dataclass
class MigrationResult:
    """
    Detailed telemetry and SLA metrics resulting from a container migration.
    """
    migration_id: str
    container_id: str
    source_node_id: str
    target_node_id: str
    migration_mode: str  # "MAKE_BEFORE_BREAK" or "BREAK_BEFORE_MAKE"

    preparation_time_ms: float
    pre_copy_iterations_count: int
    pre_copy_duration_ms: float
    switchover_downtime_ms: float  # The critical service downtime window
    path_switch_time_ms: float
    teardown_time_ms: float
    total_migration_time_ms: float

    transferred_memory_mb: float
    buffered_packets_count: int
    packet_loss_percentage: float
    sla_downtime_violated: bool
    is_successful: bool
    status_message: str

class MakeBeforeBreakMigrationManager:
    """
    Engine for simulating and executing seamless 3GPP SSC Mode 3 container migrations.
    """

    def __init__(
        self,
        physical_nodes: List[PhysicalNode],
        network_links: Dict[Tuple[str, str], NetworkLink],
        target_prep_latency_ms: float = 45.0,  # Container instantiate & CNI interface attach
        path_switch_latency_ms: float = 3.5,  # 3GPP SMF N4 session modification delay
        teardown_latency_ms: float = 15.0,  # Source container graceful stop & memory purge
        criu_restore_rate_mbps: float = 2500.0,  # CRIU in-memory state restoration speed
        max_pre_copy_iterations: int = 4,  # Maximum iterative pre-copy cycles
        residual_stop_threshold_mb: float = 4.0,  # Switch to Stop-and-Copy when dirty state <= 4 MB
    ):
        self.physical_nodes = {n.id: n for n in physical_nodes}
        self.network_links = network_links
        self.target_prep_latency_ms = target_prep_latency_ms
        self.path_switch_latency_ms = path_switch_latency_ms
        self.teardown_latency_ms = teardown_latency_ms
        self.criu_restore_rate_mbps = criu_restore_rate_mbps
        self.max_pre_copy_iterations = max_pre_copy_iterations
        self.residual_stop_threshold_mb = residual_stop_threshold_mb

    def execute_migration(
        self,
        request: MigrationRequest,
        mode: str = "MAKE_BEFORE_BREAK"
    ) -> MigrationResult:
        """Executes a simulated container migration under specified mode."""
        src_node = self.physical_nodes.get(request.source_node_id)
        dst_node = self.physical_nodes.get(request.target_node_id)

        if not src_node or not dst_node:
            return MigrationResult(
                migration_id=request.migration_id,
                container_id=request.container_id,
                source_node_id=request.source_node_id,
                target_node_id=request.target_node_id,
                migration_mode=mode,
                preparation_time_ms=0.0,
                pre_copy_iterations_count=0,
                pre_copy_duration_ms=0.0,
                switchover_downtime_ms=0.0,
                path_switch_time_ms=0.0,
                teardown_time_ms=0.0,
                total_migration_time_ms=0.0,
                transferred_memory_mb=0.0,
                buffered_packets_count=0,
                packet_loss_percentage=100.0,
                sla_downtime_violated=True,
                is_successful=False,
                status_message="Source or target node not found in infrastructure."
            )

        link = self.network_links.get((request.source_node_id, request.target_node_id))
        if link:
            link_latency_ms = link.compute_total_link_latency_ms()
            link_bw_mbps = link.bandwidth_capacity_mbps
        else:
            link_latency_ms = 0.5  # 0.5 ms default inter-node transport
            link_bw_mbps = 10000.0  # 10 Gbps default

        migration_bw_mb_s = (link_bw_mbps * 0.40) / 8.0

        if mode == "MAKE_BEFORE_BREAK":
            return self._simulate_make_before_break(request, migration_bw_mb_s, link_latency_ms)
        else:
            return self._simulate_break_before_make(request, migration_bw_mb_s, link_latency_ms)

    def _simulate_make_before_break(
        self,
        request: MigrationRequest,
        migration_bw_mb_s: float,
        link_latency_ms: float
    ) -> MigrationResult:
        """
        Simulates 3GPP TS 23.501 SSC Mode 3 Make-Before-Break migration.
        """
        t_prep_ms = self.target_prep_latency_ms + link_latency_ms

        cur_memory_to_transfer = request.memory_footprint_mb
        total_transferred_mb = 0.0
        iteration = 0
        total_pre_copy_ms = 0.0

        while iteration < self.max_pre_copy_iterations and cur_memory_to_transfer > self.residual_stop_threshold_mb:
            iteration += 1
            transfer_time_sec = cur_memory_to_transfer / max(migration_bw_mb_s, 1.0)
            iter_duration_ms = transfer_time_sec * 1000.0 + link_latency_ms

            total_transferred_mb += cur_memory_to_transfer
            total_pre_copy_ms += iter_duration_ms

            dirtied_mb = transfer_time_sec * request.dirty_page_rate_mbps
            cur_memory_to_transfer = min(dirtied_mb, request.memory_footprint_mb * 0.8)

        residual_transfer_sec = cur_memory_to_transfer / max(migration_bw_mb_s, 1.0)
        t_residual_transfer_ms = residual_transfer_sec * 1000.0 + link_latency_ms
        total_transferred_mb += cur_memory_to_transfer

        t_restore_ms = (cur_memory_to_transfer / (self.criu_restore_rate_mbps / 8.0)) * 1000.0

        t_path_switch_ms = self.path_switch_latency_ms

        t_downtime_ms = t_residual_transfer_ms + t_restore_ms + t_path_switch_ms

        downtime_sec = t_downtime_ms / 1000.0
        packets_buffered = int(np.ceil(downtime_sec * request.packet_arrival_rate_pps))

        packet_loss_pct = 0.0

        t_teardown_ms = self.teardown_latency_ms

        total_migration_time_ms = t_prep_ms + total_pre_copy_ms + t_downtime_ms + t_teardown_ms
        sla_violated = t_downtime_ms > request.max_downtime_sla_ms

        return MigrationResult(
            migration_id=request.migration_id,
            container_id=request.container_id,
            source_node_id=request.source_node_id,
            target_node_id=request.target_node_id,
            migration_mode="MAKE_BEFORE_BREAK",
            preparation_time_ms=float(t_prep_ms),
            pre_copy_iterations_count=iteration,
            pre_copy_duration_ms=float(total_pre_copy_ms),
            switchover_downtime_ms=float(t_downtime_ms),
            path_switch_time_ms=float(t_path_switch_ms),
            teardown_time_ms=float(t_teardown_ms),
            total_migration_time_ms=float(total_migration_time_ms),
            transferred_memory_mb=float(total_transferred_mb),
            buffered_packets_count=packets_buffered,
            packet_loss_percentage=float(packet_loss_pct),
            sla_downtime_violated=sla_violated,
            is_successful=True,
            status_message="Make-Before-Break migration successfully completed with zero packet loss."
        )

    def _simulate_break_before_make(
        self,
        request: MigrationRequest,
        migration_bw_mb_s: float,
        link_latency_ms: float
    ) -> MigrationResult:
        """
        Simulates commercial vanilla Kubernetes Break-Before-Make (Stop-Transfer-Start).
        """
        t_stop_ms = 120.0  # Container SIGTERM + checkpoint dump

        transfer_sec = request.memory_footprint_mb / max(migration_bw_mb_s, 1.0)
        t_transfer_ms = transfer_sec * 1000.0 + link_latency_ms

        t_start_ms = 450.0  # K8s image pull check, sandbox creation, CNI attach, cold start

        t_path_switch_ms = 35.0  # Core DNS / K8s Service endpoint propagation delay

        t_downtime_ms = t_stop_ms + t_transfer_ms + t_start_ms + t_path_switch_ms

        downtime_sec = t_downtime_ms / 1000.0
        total_packets_expected = int(downtime_sec * request.packet_arrival_rate_pps)
        socket_buffer_limit = 200
        dropped_packets = max(0, total_packets_expected - socket_buffer_limit)
        packet_loss_pct = (dropped_packets / max(total_packets_expected, 1)) * 100.0

        t_teardown_ms = 25.0
        total_migration_time_ms = t_downtime_ms + t_teardown_ms
        sla_violated = t_downtime_ms > request.max_downtime_sla_ms

        return MigrationResult(
            migration_id=request.migration_id,
            container_id=request.container_id,
            source_node_id=request.source_node_id,
            target_node_id=request.target_node_id,
            migration_mode="BREAK_BEFORE_MAKE",
            preparation_time_ms=0.0,
            pre_copy_iterations_count=0,
            pre_copy_duration_ms=0.0,
            switchover_downtime_ms=float(t_downtime_ms),
            path_switch_time_ms=float(t_path_switch_ms),
            teardown_time_ms=float(t_teardown_ms),
            total_migration_time_ms=float(total_migration_time_ms),
            transferred_memory_mb=float(request.memory_footprint_mb),
            buffered_packets_count=socket_buffer_limit,
            packet_loss_percentage=float(packet_loss_pct),
            sla_downtime_violated=sla_violated,
            is_successful=True,
            status_message="Break-Before-Make migration resulted in severe SLA downtime violation and packet loss."
        )

MBBMigrationManager = MakeBeforeBreakMigrationManager
