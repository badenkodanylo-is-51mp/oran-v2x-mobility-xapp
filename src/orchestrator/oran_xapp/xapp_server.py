"""HTTP server for xApp health probes, metrics, and E2 indications."""

import sys
import json
import time
import threading
from http.server import HTTPServer, BaseHTTPRequestHandler
from socketserver import ThreadingMixIn
from typing import Optional, Dict, Any

if sys.platform == "win32":
    if sys.stdout:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    if sys.stderr:
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")

from .xapp_core import (
    ORANNearRTRICxApp,
    E2IndicationHeader,
    E2KPMTelemetry,
    E2ControlOutcome,
)

class ThreadedHTTPServer(ThreadingMixIn, HTTPServer):
    """Multi-threaded HTTP Server for concurrent O-RAN E2 telemetry streams."""
    daemon_threads = True
    allow_reuse_address = True

class ORANxAppHTTPHandler(BaseHTTPRequestHandler):
    """HTTP Request Handler for O-RAN xApp REST and Telemetry Endpoints."""

    server_xapp: ORANNearRTRICxApp

    def log_message(self, _format: str, *_args: Any) -> None:
        """Suppress default HTTP server access logs to prevent clutter."""
        pass

    def _send_json_response(self, status_code: int, data: Dict[str, Any]) -> None:
        """Helper to send JSON response."""
        response_bytes = json.dumps(data, indent=2).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.end_headers()
        self.wfile.write(response_bytes)

    def _send_text_response(self, status_code: int, text: str, content_type: str = "text/plain") -> None:
        """Helper to send plain text response."""
        response_bytes = text.encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", f"{content_type}; charset=utf-8")
        self.send_header("Content-Length", str(len(response_bytes)))
        self.end_headers()
        self.wfile.write(response_bytes)

    def do_GET(self) -> None:
        """Handles HTTP GET requests for health probes and metrics."""
        path = self.path.split("?")[0]
        xapp = self.server_xapp

        if path in ("/health/alive", "/health/live"):
            self._send_json_response(200, {
                "status": "alive",
                "xapp_name": xapp.config.xapp_name,
                "version": xapp.config.xapp_version,
                "timestamp_ms": time.time() * 1000.0,
            })
        elif path in ("/health/ready", "/health"):
            self._send_json_response(200, {
                "status": "ready",
                "ran_function_id": xapp.config.ran_function_id,
                "active_nodes_count": len(xapp.nodes_dict),
                "timestamp_ms": time.time() * 1000.0,
            })
        elif path == "/metrics":
            metrics_text = xapp.generate_prometheus_metrics()
            self._send_text_response(200, metrics_text, "text/plain; version=0.0.4")
        elif path == "/ric/v1/stats":
            stats = xapp.get_summary_stats()
            self._send_json_response(200, stats)
        else:
            self._send_json_response(404, {"error": "Not Found", "path": path})

    def do_POST(self) -> None:
        """Handles HTTP POST requests for subscriptions and E2 indication messages."""
        path = self.path.split("?")[0]
        xapp = self.server_xapp

        content_length = int(self.headers.get("Content-Length", 0))
        if content_length <= 0:
            self._send_json_response(400, {"error": "Missing or empty request body"})
            return

        body_raw = self.rfile.read(content_length).decode("utf-8", errors="replace")
        try:
            payload = json.loads(body_raw)
        except json.JSONDecodeError as err:
            self._send_json_response(400, {"error": f"Invalid JSON syntax: {str(err)}"})
            return

        if path == "/ric/v1/subscriptions":
            sub_id = payload.get("subscription_id", f"sub_{int(time.time() * 1000)}")
            criteria = payload.get("criteria", {})
            xapp.register_subscription(sub_id, criteria)
            self._send_json_response(201, {
                "status": "CREATED",
                "subscription_id": sub_id,
                "ran_function_id": xapp.config.ran_function_id,
            })
        elif path in ("/ric/v1/e2/indication", "/v1/indication"):
            try:
                header_data = payload.get("header", {})
                header = E2IndicationHeader(
                    ran_function_id=header_data.get("ran_function_id", xapp.config.ran_function_id),
                    ue_id=header_data.get("ue_id", "CAV_DEFAULT_01"),
                    cell_id=header_data.get("cell_id", "MEC_Node_01"),
                    timestamp_ms=header_data.get("timestamp_ms", time.time() * 1000.0),
                    sequence_number=header_data.get("sequence_number", 0),
                )

                telem_data = payload.get("telemetry", {})
                telemetry = E2KPMTelemetry(
                    rsrp_dbm=float(telem_data.get("rsrp_dbm", -85.0)),
                    sinr_db=float(telem_data.get("sinr_db", 14.0)),
                    is_los=bool(telem_data.get("is_los", True)),
                    queue_length=int(telem_data.get("queue_length", 2)),
                    packet_arrival_rate_pps=float(telem_data.get("packet_arrival_rate_pps", 5000.0)),
                    edge_cpu_utilization=float(telem_data.get("edge_cpu_utilization", 0.45)),
                    candidate_cell_id=telem_data.get("candidate_cell_id"),
                    candidate_edge_cpu_utilization=telem_data.get("candidate_edge_cpu_utilization"),
                    vehicle_speed_mps=float(telem_data.get("vehicle_speed_mps", 13.88)),
                    vehicle_position_x=float(telem_data.get("vehicle_position_x", 0.0)),
                    vehicle_position_y=float(telem_data.get("vehicle_position_y", 0.0)),
                    heading_deg=float(telem_data.get("heading_deg", 0.0)),
                )

                outcome: E2ControlOutcome = xapp.handle_e2_indication(header, telemetry)

                outcome_dict = {
                    "status": outcome.status,
                    "action_type": outcome.action_type,
                    "ue_id": outcome.ue_id,
                    "source_cell_id": outcome.source_cell_id,
                    "target_cell_id": outcome.target_cell_id,
                    "target_node_id": outcome.target_node_id,
                    "target_mec_ip": outcome.target_mec_ip,
                    "mbb_tunnel_endpoint_id": outcome.mbb_tunnel_endpoint_id,
                    "estimated_e2e_latency_ms": round(outcome.estimated_e2e_latency_ms, 4),
                    "inference_latency_ms": round(outcome.inference_latency_ms, 4),
                    "switchover_downtime_ms": round(outcome.switchover_downtime_ms, 4),
                    "packet_loss_count": outcome.packet_loss_count,
                    "timestamp_ms": outcome.timestamp_ms,
                    "reason": outcome.reason,
                }
                self._send_json_response(200, outcome_dict)
            except Exception as exc:
                self._send_json_response(500, {"error": "Internal Processing Error", "details": str(exc)})
        else:
            self._send_json_response(404, {"error": "Endpoint Not Found", "path": path})

class ORANxAppHTTPServer:
    """Manages the lifecycle of the O-RAN xApp HTTP Server."""

    def __init__(self, xapp: Optional[ORANNearRTRICxApp] = None, host: str = "0.0.0.0", port: int = 8080):
        self.xapp = xapp or ORANNearRTRICxApp()
        self.host = host
        self.port = port
        self.server: Optional[ThreadedHTTPServer] = None
        self.server_thread: Optional[threading.Thread] = None
        self.is_running = False

    def start(self) -> None:
        """Starts the HTTP server on a background daemon thread."""
        handler_cls = ORANxAppHTTPHandler
        handler_cls.server_xapp = self.xapp
        self.server = ThreadedHTTPServer((self.host, self.port), handler_cls)
        self.server_thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.server_thread.start()
        self.is_running = True

    def stop(self) -> None:
        """Gracefully shuts down the HTTP server."""
        if self.server:
            self.server.shutdown()
            self.server.server_close()
        self.is_running = False
