"""Local background campaign manager and versioned HTTP API."""
from __future__ import annotations

import json
import logging
import os
import re
import sys
import tempfile
import threading
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable
from urllib.parse import parse_qs, unquote, urlsplit

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from pydantic import ValidationError

from src.agent.adapters import DrivingAdapter
from src.agent.dashboard_contract import (
    append_campaign_event,
    load_campaign_dashboard_data,
    write_campaign_dashboard_snapshot,
)
from src.agent.orchestration import build_perception_campaign_graph, make_initial_state
from src.agent.orchestration_state import AgentCampaignConfig

LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "artifacts" / "dashboard_campaigns"
CAMPAIGN_ID_PATTERN = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


class CampaignServiceError(Exception):
    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def _now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _atomic_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", prefix=f".{path.name}.",
            dir=path.parent, delete=False,
        ) as file:
            temporary_path = file.name
            json.dump(payload, file, indent=2, ensure_ascii=False)
            file.write("\n")
            file.flush()
            os.fsync(file.fileno())
        os.replace(temporary_path, path)
    finally:
        if temporary_path and os.path.exists(temporary_path):
            os.unlink(temporary_path)


def _status_path(campaign_dir: Path) -> Path:
    return campaign_dir / "metadata" / "dashboard_status.json"


class CampaignManager:
    """Runs the production LangGraph in a background thread and persists status."""

    def __init__(
        self,
        output_root: str | Path = DEFAULT_OUTPUT_ROOT,
        *,
        adapter_factory: Callable[[], Any] = DrivingAdapter,
        graph_factory: Callable[..., Any] = build_perception_campaign_graph,
        allow_custom_resources: bool = False,
    ) -> None:
        self.output_root = Path(output_root).expanduser().resolve()
        self.output_root.mkdir(parents=True, exist_ok=True)
        self.adapter_factory = adapter_factory
        self.graph_factory = graph_factory
        self.allow_custom_resources = allow_custom_resources
        self._lock = threading.RLock()
        self._threads: dict[str, threading.Thread] = {}
        self._recover_interrupted_campaigns()

    def _recover_interrupted_campaigns(self) -> None:
        for campaign_dir in self.output_root.iterdir():
            path = _status_path(campaign_dir)
            if not campaign_dir.is_dir() or not path.is_file():
                continue
            try:
                status = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                LOGGER.warning("Could not inspect campaign status %s: %s", path, exc)
                continue
            if status.get("status") == "running":
                status.update({
                    "status": "interrupted",
                    "error": "Backend stopped while this campaign was running; resume from persisted graph history.",
                    "updated_at": _now(),
                })
                _atomic_json(path, status)

    def build_config(self, values: dict[str, Any]) -> AgentCampaignConfig:
        if not isinstance(values, dict):
            raise CampaignServiceError("Campaign configuration must be a JSON object")
        requested_domain = values.get("domain", "driving")
        if requested_domain != "driving":
            raise CampaignServiceError("This dashboard MVP supports only the driving domain")
        dataset_config_path = Path(str(
            values.get("dataset_config") or "configs/domain2_idd.yaml"
        )).expanduser()
        if not dataset_config_path.is_absolute():
            dataset_config_path = PROJECT_ROOT / dataset_config_path
        dataset_config_path = dataset_config_path.resolve()
        expected_dataset_config = (PROJECT_ROOT / "configs" / "domain2_idd.yaml").resolve()
        if not self.allow_custom_resources and dataset_config_path != expected_dataset_config:
            raise CampaignServiceError(
                "The dashboard MVP is locked to configs/domain2_idd.yaml."
            )
        checkpoint_path = Path(str(
            values.get("checkpoint_path")
            or "iddaw_yolov8m_baseline/weights/best.pt"
        )).expanduser()
        if not checkpoint_path.is_absolute():
            checkpoint_path = PROJECT_ROOT / checkpoint_path
        checkpoint_path = checkpoint_path.resolve()
        expected_checkpoint = (
            PROJECT_ROOT / "iddaw_yolov8m_baseline" / "weights" / "best.pt"
        ).resolve()
        if not self.allow_custom_resources and checkpoint_path != expected_checkpoint:
            raise CampaignServiceError(
                "The dashboard MVP is locked to the verified IDD-AW checkpoint."
            )
        if values.get("dataset_split", "val") != "val":
            raise CampaignServiceError("The dashboard MVP uses the IDD-AW validation split.")
        domain_options = values.get("domain_options", {})
        if not isinstance(domain_options, dict):
            raise CampaignServiceError("domain_options must be a JSON object")
        if domain_options.get("device", "cpu") != "cpu":
            raise CampaignServiceError("The dashboard MVP currently supports CPU inference only.")
        config_values = {
            **values,
            "campaign_id": values.get("campaign_id") or f"dashboard-{uuid.uuid4().hex[:12]}",
            "domain": "driving",
            "dataset_config": str(
                dataset_config_path if self.allow_custom_resources else expected_dataset_config
            ),
            "output_dir": str(self.output_root),
            "checkpoint_path": str(
                checkpoint_path if self.allow_custom_resources else expected_checkpoint
            ),
            "domain_options": {
                "device": "cpu",
                "conf_threshold": 0.25,
                **domain_options,
            },
        }
        try:
            return AgentCampaignConfig.model_validate(config_values)
        except ValidationError as exc:
            raise CampaignServiceError(f"Invalid campaign configuration: {exc}") from exc

    def validate(self, values: dict[str, Any]) -> dict[str, Any]:
        config = self.build_config(values)
        try:
            dataset_info = self.adapter_factory().validate_config(config)
        except (OSError, ValueError, RuntimeError) as exc:
            raise CampaignServiceError(f"Campaign validation failed: {exc}") from exc
        return {
            "api_version": 1,
            "valid": True,
            "configuration": config.model_dump(mode="json"),
            "dataset_info": dataset_info,
        }

    def start(
        self,
        values: dict[str, Any],
        *,
        resume: bool = False,
        expected_campaign_id: str | None = None,
    ) -> dict[str, Any]:
        config = self.build_config(values)
        try:
            self.adapter_factory().validate_config(config)
        except (OSError, ValueError, RuntimeError) as exc:
            raise CampaignServiceError(f"Campaign validation failed: {exc}") from exc
        if expected_campaign_id and config.campaign_id != expected_campaign_id:
            raise CampaignServiceError(
                "Resume campaign ID does not match the requested campaign.",
                409,
            )
        campaign_dir = self.output_root / config.campaign_id
        config_path = campaign_dir / "metadata" / "orchestration_config.json"
        with self._lock:
            active = [
                campaign_id
                for campaign_id, thread in self._threads.items()
                if thread.is_alive()
            ]
            if active:
                raise CampaignServiceError(
                    f"Campaign {active[0]!r} is already running; wait for it to finish.",
                    409,
                )
            if config_path.is_file():
                if not resume:
                    raise CampaignServiceError(
                        f"Campaign ID {config.campaign_id!r} already exists; choose a new ID or resume it.",
                        409,
                    )
                previous = self._read_status(campaign_dir)
                if previous.get("status") not in {"interrupted", "running"}:
                    raise CampaignServiceError(
                        "Only an interrupted campaign can be resumed.",
                        409,
                    )
                saved_config = json.loads(config_path.read_text(encoding="utf-8"))
                if saved_config != config.model_dump(mode="json"):
                    raise CampaignServiceError(
                        "Resume configuration must exactly match the persisted campaign configuration.",
                        409,
                    )
            elif resume:
                raise CampaignServiceError("Cannot resume a campaign that does not exist.", 404)

            now = _now()
            existing = self._read_status(campaign_dir) if resume else {}
            if not resume:
                _atomic_json(config_path, config.model_dump(mode="json"))
            status = {
                **existing,
                "api_version": 1,
                "campaign_id": config.campaign_id,
                "status": "running",
                "objective": config.objective,
                "current_iteration": existing.get("current_iteration", 0),
                "iterations_requested": config.max_iterations,
                "started_at": existing.get("started_at", now),
                "updated_at": now,
                "active_stage": None,
                "error": None,
            }
            _atomic_json(_status_path(campaign_dir), status)
            thread = threading.Thread(
                target=self._run_campaign,
                args=(config, campaign_dir),
                name=f"perceptron-campaign-{config.campaign_id}",
                daemon=True,
            )
            self._threads[config.campaign_id] = thread
            thread.start()
        return {
            "api_version": 1,
            "campaign_id": config.campaign_id,
            "status": "running",
            "status_url": f"/api/v1/campaigns/{config.campaign_id}",
            "events_url": f"/api/v1/campaigns/{config.campaign_id}/events",
        }

    def _run_campaign(self, config: AgentCampaignConfig, campaign_dir: Path) -> None:
        try:
            adapter = self.adapter_factory()
            graph = self.graph_factory({"driving": adapter})
            final_report: dict[str, Any] | None = None
            for update in graph.stream(make_initial_state(config), stream_mode="updates"):
                for node_name, node_update in update.items():
                    if node_name == "finalize_campaign":
                        final_report = node_update.get("final_report")
                    previous_iteration = int(
                        self._read_status(campaign_dir).get("current_iteration", 0)
                    )
                    self._refresh_status(
                        campaign_dir,
                        current_iteration=int(node_update.get("iteration", previous_iteration)),
                        active_stage=self._active_stage(campaign_dir),
                    )
            report_path = campaign_dir / "final_report.json"
            if report_path.is_file():
                report = json.loads(report_path.read_text(encoding="utf-8"))
            elif final_report is not None:
                report = final_report
                _atomic_json(report_path, report)
            else:
                raise RuntimeError("LangGraph finished without writing a final campaign report")
            write_campaign_dashboard_snapshot(self.output_root, config.campaign_id)
            self._refresh_status(
                campaign_dir,
                status=report.get("status", "completed"),
                current_iteration=int(report.get("iterations_completed", 0)),
                active_stage=None,
                completed_at=report.get("completed_at", _now()),
            )
        except Exception as exc:
            LOGGER.exception("Campaign %s failed in the background", config.campaign_id)
            failure = {
                "stage": "dashboard_worker",
                "error_type": type(exc).__name__,
                "message": str(exc),
                "timestamp": _now(),
            }
            report_path = campaign_dir / "final_report.json"
            if not report_path.is_file():
                _atomic_json(report_path, {
                    "campaign_id": config.campaign_id,
                    "domain": config.domain,
                    "objective": config.objective,
                    "status": "failed",
                    "iterations_requested": config.max_iterations,
                    "iterations_completed": 0,
                    "history": [],
                    "errors": [failure],
                    "warnings": [],
                    "artifact_dir": str(campaign_dir),
                    "completed_at": failure["timestamp"],
                })
            try:
                append_campaign_event(
                    campaign_dir,
                    campaign_id=config.campaign_id,
                    iteration=0,
                    event_type="campaign_failed",
                    status="failed",
                    payload=failure,
                    timestamp=failure["timestamp"],
                )
            except OSError:
                LOGGER.exception("Could not persist campaign failure event for %s", config.campaign_id)
            self._refresh_status(
                campaign_dir,
                status="failed",
                active_stage=None,
                error=failure,
                completed_at=failure["timestamp"],
            )

    @staticmethod
    def _active_stage(campaign_dir: Path) -> str | None:
        events_path = campaign_dir / "metadata" / "events.jsonl"
        if not events_path.is_file():
            return None
        active: tuple[int, str] | None = None
        with events_path.open("r", encoding="utf-8") as file:
            for line in file:
                if not line.strip():
                    continue
                event = json.loads(line)
                stage_id = event.get("stage_id")
                if not stage_id:
                    continue
                key = (int(event.get("iteration", 0)), stage_id)
                if event.get("event_type") == "stage_started":
                    active = key
                elif event.get("event_type") == "stage_completed" and active == key:
                    active = None
        return None if active is None else active[1]

    @staticmethod
    def _read_status(campaign_dir: Path) -> dict[str, Any]:
        path = _status_path(campaign_dir)
        if not path.is_file():
            return {}
        try:
            value = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError) as exc:
            raise CampaignServiceError(f"Could not read campaign status: {exc}", 500) from exc
        if not isinstance(value, dict):
            raise CampaignServiceError("Campaign status is not a JSON object", 500)
        return value

    def _refresh_status(
        self,
        campaign_dir: Path,
        *,
        status: str | None = None,
        current_iteration: int | None = None,
        active_stage: str | None = None,
        error: dict[str, Any] | None = None,
        completed_at: str | None = None,
    ) -> None:
        current = self._read_status(campaign_dir)
        current.update({
            "status": status or current.get("status", "running"),
            "updated_at": _now(),
            "active_stage": active_stage,
        })
        if current_iteration is not None:
            current["current_iteration"] = current_iteration
        if error is not None:
            current["error"] = error
        if completed_at is not None:
            current["completed_at"] = completed_at
        _atomic_json(_status_path(campaign_dir), current)

    def get_campaign(self, campaign_id: str) -> dict[str, Any]:
        campaign_dir = self._campaign_directory(campaign_id)
        if not (campaign_dir / "metadata" / "orchestration_config.json").is_file():
            raise CampaignServiceError(f"Campaign {campaign_id!r} was not found", 404)
        status = self._read_status(campaign_dir)
        try:
            data = load_campaign_dashboard_data(self.output_root, campaign_id)
        except FileNotFoundError as exc:
            raise CampaignServiceError(str(exc), 404) from exc
        result = data.model_dump(mode="json")
        result["status"] = status.get("status", data.status)
        result["started_at"] = status.get("started_at")
        result["updated_at"] = status.get("updated_at")
        result["completed_at"] = status.get("completed_at")
        result["active_stage"] = self._active_stage(campaign_dir) or status.get("active_stage")
        result["current_iteration"] = max(
            int(status.get("current_iteration", 0)),
            data.current_iteration,
        )
        if result["status"] == "running" and (
            result["current_iteration"] == 0
            or result["active_stage"] == "initialize_campaign"
        ):
            result["status"] = "initializing"
        result["iterations_requested"] = status.get(
            "iterations_requested",
            data.configuration.get("max_iterations", 0),
        )
        result["error"] = status.get("error")
        return result

    def get_events(self, campaign_id: str, after: int = 0) -> dict[str, Any]:
        if after < 0:
            raise CampaignServiceError("Event cursor must be non-negative")
        campaign = self.get_campaign(campaign_id)
        events = [
            event for event in campaign["events"]
            if int(event.get("sequence") or 0) > after
        ]
        last_sequence = max(
            (int(event.get("sequence") or 0) for event in campaign["events"]),
            default=after,
        )
        return {
            "api_version": 1,
            "campaign_id": campaign_id,
            "events": events,
            "next_after": last_sequence,
            "status": campaign["status"],
        }

    def list_campaigns(self) -> list[dict[str, Any]]:
        campaigns = []
        for campaign_dir in sorted(self.output_root.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
            if not campaign_dir.is_dir():
                continue
            config_path = campaign_dir / "metadata" / "orchestration_config.json"
            if not config_path.is_file():
                continue
            try:
                campaign = self.get_campaign(campaign_dir.name)
                campaigns.append({
                    "campaign_id": campaign["campaign_id"],
                    "status": campaign["status"],
                    "objective": campaign["configuration"].get("objective"),
                    "current_iteration": campaign["current_iteration"],
                    "iterations_requested": campaign["iterations_requested"],
                    "started_at": campaign["started_at"],
                    "updated_at": campaign["updated_at"],
                })
            except (CampaignServiceError, ValueError) as exc:
                LOGGER.warning("Could not list campaign %s: %s", campaign_dir.name, exc)
        return campaigns

    def _campaign_directory(self, campaign_id: str) -> Path:
        if not CAMPAIGN_ID_PATTERN.fullmatch(campaign_id):
            raise CampaignServiceError("Invalid campaign ID")
        campaign_dir = (self.output_root / campaign_id).resolve()
        try:
            campaign_dir.relative_to(self.output_root)
        except ValueError as exc:
            raise CampaignServiceError("Campaign ID escapes the output root") from exc
        return campaign_dir


def make_api_server(
    manager: CampaignManager | None = None,
    *,
    host: str = "127.0.0.1",
    port: int = 8765,
) -> ThreadingHTTPServer:
    campaign_manager = manager or CampaignManager()

    class Handler(BaseHTTPRequestHandler):
        server_version = "PerceptronCampaignAPI/1"

        def log_message(self, format_string: str, *args: Any) -> None:
            LOGGER.info("%s - %s", self.address_string(), format_string % args)

        def _write_json(self, status_code: int, payload: dict[str, Any]) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _body(self) -> dict[str, Any]:
            try:
                content_length = int(self.headers.get("Content-Length", "0"))
            except ValueError as exc:
                raise CampaignServiceError("Invalid Content-Length") from exc
            if content_length <= 0 or content_length > 1_000_000:
                raise CampaignServiceError("Request body must be between 1 byte and 1 MB")
            try:
                data = json.loads(self.rfile.read(content_length))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise CampaignServiceError(f"Invalid JSON request body: {exc}") from exc
            if not isinstance(data, dict):
                raise CampaignServiceError("Request body must be a JSON object")
            return data

        def _handle(self, operation: Callable[[], dict[str, Any]]) -> None:
            try:
                self._write_json(200, operation())
            except CampaignServiceError as exc:
                self._write_json(exc.status_code, {"error": str(exc), "api_version": 1})
            except (OSError, ValueError) as exc:
                LOGGER.exception("Campaign API request failed")
                self._write_json(500, {
                    "error": f"{type(exc).__name__}: {exc}",
                    "api_version": 1,
                })

        def do_GET(self) -> None:
            parsed = urlsplit(self.path)
            parts = [unquote(part) for part in parsed.path.strip("/").split("/") if part]
            if parts == ["api", "v1", "health"]:
                self._handle(lambda: {
                    "api_version": 1,
                    "status": "ok",
                    "domain": "driving",
                })
                return
            if parts == ["api", "v1", "campaigns"]:
                self._handle(lambda: {
                    "api_version": 1,
                    "campaigns": campaign_manager.list_campaigns(),
                })
                return
            if len(parts) == 4 and parts[:3] == ["api", "v1", "campaigns"]:
                campaign_id = parts[3]
                self._handle(lambda: campaign_manager.get_campaign(campaign_id))
                return
            if len(parts) == 5 and parts[:3] == ["api", "v1", "campaigns"] and parts[4] == "events":
                campaign_id = parts[3]
                query = parse_qs(parsed.query)
                try:
                    after = int(query.get("after", ["0"])[0])
                except ValueError:
                    self._write_json(400, {"error": "'after' must be an integer", "api_version": 1})
                    return
                self._handle(lambda: campaign_manager.get_events(campaign_id, after))
                return
            self._write_json(404, {"error": "Not found", "api_version": 1})

        def do_POST(self) -> None:
            parsed = urlsplit(self.path)
            if parsed.path == "/api/v1/campaigns/validate":
                try:
                    values = self._body()
                    self._handle(lambda: campaign_manager.validate(values))
                except CampaignServiceError as exc:
                    self._write_json(exc.status_code, {"error": str(exc), "api_version": 1})
                return
            if parsed.path == "/api/v1/campaigns":
                try:
                    values = self._body()
                    self._handle(lambda: campaign_manager.start(values))
                except CampaignServiceError as exc:
                    self._write_json(exc.status_code, {"error": str(exc), "api_version": 1})
                return
            parts = [unquote(part) for part in parsed.path.strip("/").split("/") if part]
            if (
                len(parts) == 5
                and parts[:3] == ["api", "v1", "campaigns"]
                and parts[4] == "resume"
            ):
                campaign_id = parts[3]
                try:
                    body = self._body()
                    self._handle(lambda: campaign_manager.start(
                        body,
                        resume=True,
                        expected_campaign_id=campaign_id,
                    ))
                except CampaignServiceError as exc:
                    self._write_json(exc.status_code, {"error": str(exc), "api_version": 1})
                return
            self._write_json(404, {"error": "Not found", "api_version": 1})

    server = ThreadingHTTPServer((host, port), Handler)
    server.daemon_threads = True
    server.manager = campaign_manager
    return server


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    host = os.environ.get("PERCEPTRON_API_HOST", "127.0.0.1")
    port = int(os.environ.get("PERCEPTRON_API_PORT", "8765"))
    server = make_api_server(host=host, port=port)
    LOGGER.info("Perceptron campaign API listening at http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping Perceptron campaign API")
    finally:
        server.shutdown()
        server.server_close()


if __name__ == "__main__":
    main()
