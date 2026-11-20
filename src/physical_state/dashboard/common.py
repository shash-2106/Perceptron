"""Shared dashboard helpers: cached context, rendering, images, charts and background-job widgets.

Rule: the dashboard never computes or invents results. Everything shown comes
from the database, saved artifacts, or a model/simulator call made right now.
"""
from __future__ import annotations

import json
from typing import Any

import altair as alt
import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.physical_state.core.schemas import ScenarioSpec
from src.physical_state.runtime import AppContext, build_context
from src.physical_state.simulation.base import RenderedSample
from src.physical_state.simulation.registry import create_simulators

ENV_LABELS = {
    "surface": "Demo 1 · Dynamic industrial surface",
    "rotating": "Demo 2 · Rotating mechanical component",
    "outdoor": "Demo 3 · Outdoor structure",
}
DECISION_ICON = {"normal": "🟢 normal", "changed": "🔴 changed", "ambiguous": "🟡 ambiguous (escalated)"}
STATUS_ICON = {"running": "🔵", "completed": "🟢", "failed": "🔴", "paused": "⏸️", "awaiting_approval": "🟡",
               "stopped": "⏹️", "created": "⚪", "starting": "🔵", "succeeded": "🟢", "cancelled": "⏹️",
               "PASS": "🟢", "FAIL": "🔴", "INVALID": "🟠", "production": "⭐", "candidate": "🔸",
               "rejected": "✖️", "archived": "📦", "proposed": "🟡", "approved": "🟢"}


@st.cache_resource
def get_ctx() -> AppContext:
    return build_context(log=False)


@st.cache_resource
def get_simulators() -> dict:
    return create_simulators(get_ctx().config)


def env_label(name: str) -> str:
    return ENV_LABELS.get(name, name)


def pct(value: Any, digits: int = 1) -> str:
    return "n/a" if value is None else f"{100 * value:.{digits}f}%"


def num(value: Any, digits: int = 3) -> str:
    return "n/a" if value is None else f"{value:.{digits}f}"


def badge(status: str | None) -> str:
    return f"{STATUS_ICON.get(status or '', '')} {status}"


@st.cache_data(max_entries=128, show_spinner=False)
def render_spec_json(spec_json: str) -> RenderedSample:
    spec = ScenarioSpec.model_validate_json(spec_json)
    return get_simulators()[spec.environment].render(spec)


def render_spec(spec: ScenarioSpec) -> RenderedSample:
    return render_spec_json(spec.model_dump_json())


def upscale(image: np.ndarray, size: int = 160) -> np.ndarray:
    return cv2.resize(image, (size, size), interpolation=cv2.INTER_NEAREST)


def overlay(frame: np.ndarray, mask: np.ndarray, colour=(255, 30, 30), alpha: float = 0.55) -> np.ndarray:
    if mask.shape != frame.shape[:2]:
        mask = cv2.resize(mask.astype(np.float32), frame.shape[1::-1], interpolation=cv2.INTER_LINEAR)
    a = np.clip(mask, 0, 1)[..., None] * alpha
    return (frame * (1 - a) + np.array(colour, np.float32) * a).astype(np.uint8)


def image_row(images: list[np.ndarray], captions: list[str], size: int = 120) -> None:
    st.image([upscale(i, size) for i in images], caption=captions, width=size)


def sample_rows(sample: RenderedSample, *, size: int = 110, show_clean: bool = True, show_mask: bool = True) -> None:
    t = len(sample.frames)
    gt = sample.ground_truth
    labels = [f"t={i}{' ⚑' if gt.frames[i].defect_present else ''}" for i in range(t)]
    st.caption("Reference (healthy object, nominal conditions) · then the observed sequence. ⚑ = defect present")
    image_row([sample.reference, *sample.frames], ["reference", *labels], size)
    if show_clean:
        st.caption("Same physical state under nominal observation (what changed physically)")
        image_row(list(sample.clean_frames), labels, size)
    if show_mask:
        st.caption("Simulator ground-truth defect mask (visible part)")
        image_row([overlay(f, m) for f, m in zip(sample.frames, sample.masks)], labels, size)


def ground_truth_frame(sample: RenderedSample) -> pd.DataFrame:
    rows = []
    for frame in sample.ground_truth.frames:
        rows.append({"frame": frame.frame_index, "defect severity": round(frame.defect_severity, 3),
                     "defect visibility": None if frame.defect_visibility is None else round(frame.defect_visibility, 3),
                     "scene visibility": round(frame.scene_visibility, 3), "observable": frame.observable,
                     "conditions": ", ".join(f"{k}={v:.2f}" for k, v in frame.observation_intensity.items() if v > 0)
                     or "nominal"})
    return pd.DataFrame(rows)


def json_block(payload: Any, label: str = "Details") -> None:
    with st.expander(label):
        st.code(json.dumps(payload, indent=2, default=str), language="json")


# --------------------------------------------------------------------------- charts


def bar_chart(df: pd.DataFrame, x: str, y: str, *, color: str | None = None, title: str = "",
              y_format: str = ".0%", height: int = 260, horizontal: bool = False) -> None:
    if df.empty:
        st.info(f"No data yet for: {title or y}")
        return
    if horizontal:
        enc = {"y": alt.Y(f"{x}:N", sort="-x", title=None), "x": alt.X(f"{y}:Q", axis=alt.Axis(format=y_format))}
    else:
        enc = {"x": alt.X(f"{x}:N", title=None, axis=alt.Axis(labelAngle=-30)),
               "y": alt.Y(f"{y}:Q", axis=alt.Axis(format=y_format))}
    if color:
        enc["color"] = alt.Color(f"{color}:N")
        if not horizontal:
            enc["xOffset"] = alt.XOffset(f"{color}:N")
    tooltip = [c for c in df.columns if df[c].dtype != object or c in (x, color)]
    chart = alt.Chart(df, title=title).mark_bar().encode(**enc, tooltip=tooltip).properties(height=height)
    st.altair_chart(chart, width="stretch")


def line_chart(df: pd.DataFrame, x: str, y: str, *, color: str | None = None, title: str = "",
               y_format: str = ".0%", height: int = 260, x_type: str = "O") -> None:
    if df.empty:
        st.info(f"No data yet for: {title or y}")
        return
    enc = {"x": alt.X(f"{x}:{x_type}"), "y": alt.Y(f"{y}:Q", axis=alt.Axis(format=y_format))}
    if color:
        enc["color"] = alt.Color(f"{color}:N")
    chart = alt.Chart(df, title=title).mark_line(point=True).encode(**enc, tooltip=list(df.columns)).properties(
        height=height)
    st.altair_chart(chart, width="stretch")


# --------------------------------------------------------------------------- background jobs


def start_job(kind: str, args: list[str], label: str) -> str:
    job_id = get_ctx().jobs.start(kind, args, label=label)
    st.session_state[f"job:{kind}"] = job_id
    return job_id


def active_jobs(kind: str | None = None) -> list[dict]:
    return get_ctx().jobs.active(kind)


def job_panel(job: dict, *, lines: int = 25, key: str = "") -> None:
    st.markdown(f"**{job['label']}** — {badge(job['state'])} · started {job['started_at'][:19]}")
    if job.get("error"):
        st.error(job["error"])
    log = get_ctx().jobs.log_tail(job["job_id"], lines)
    if log:
        st.code(log, language="text")
    if job["state"] in ("running", "starting"):
        if st.button("Cancel job", key=f"cancel-{job['job_id']}-{key}"):
            get_ctx().jobs.cancel(job["job_id"])
            st.rerun()


def sidebar() -> None:
    ctx = get_ctx()
    with st.sidebar:
        production = ctx.database.get_production_model()
        st.markdown(f"**Profile:** `{ctx.config.settings.run_profile}` · **Simulator:** "
                    f"`{ctx.config.settings.generator_version}`")
        st.markdown(f"**Production model:** `{production['version'] if production else 'none yet'}`")
        running = active_jobs()
        st.markdown(f"**Background jobs running:** {len(running)}")
        for job in running:
            st.caption(f"▶ {job['label']}")
        st.text_input("Reviewer name (for approvals)", key="reviewer", placeholder="e.g. your name")
        if st.button("↻ Refresh"):
            st.rerun()


def model_options(include_rejected: bool = True) -> list[str]:
    rows = get_ctx().database.list_model_versions()
    return [r["version"] for r in rows if include_rejected or r["status"] != "rejected"]


def production_version() -> str | None:
    row = get_ctx().database.get_production_model()
    return row["version"] if row else None


@st.cache_resource(max_entries=6)
def cached_predictor(version: str, sha: str, mc_samples: int):
    from src.physical_state.training.model_store import load_predictor
    predictor, _ = load_predictor(get_ctx().config, get_ctx().database, version, mc_samples=mc_samples)
    return predictor


def predictor_for(version: str, mc_samples: int | None = None):
    row = get_ctx().database.get_model_version(version)
    return cached_predictor(version, row["checkpoint_sha256"], mc_samples or get_ctx().config.inference.mc_dropout_samples)
