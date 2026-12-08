"""
Perceptron Dashboard: IDD-AW campaign monitoring, stress benchmarking, and interactive perception.
"""
from pathlib import Path
import sys

# Ensure repository root is in sys.path before local imports
ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from datetime import datetime, timezone
import html
import json
import os
import uuid

import cv2
import numpy as np
import pandas as pd
import requests
import streamlit as st

try:
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from ultralytics import YOLO
from src.agent.adapters import DrivingAdapter
from src.dashboard.workflow_view import (
    WORKFLOW_STAGES,
    reduce_workflow_events,
    stage_status_for_iteration,
)

# --------------------------------------------------
# 1. PROJECT PATHS & CONSTANTS
# --------------------------------------------------
API_BASE_URL = os.environ.get("PERCEPTRON_API_URL", "http://127.0.0.1:8765").rstrip("/")

CHECKPOINT = ROOT / "iddaw_yolov8m_baseline" / "weights" / "best.pt"
if not CHECKPOINT.exists():
    CHECKPOINT = ROOT / "best.pt"

DATASET = ROOT / "data" / "processed" / "idd_aw"
IMAGE_DIR = DATASET / "images" / "val"
LABEL_DIR = DATASET / "labels" / "val"
RESULTS_CSV = ROOT / "iddaw_yolov8m_baseline" / "results.csv"

DRIVING_BENCHMARK_CSV = ROOT / "outputs" / "stress_benchmark" / "driving" / "stress_benchmark_summary.csv"
DRIVING_FAILURES_DIR = ROOT / "outputs" / "stress_benchmark" / "driving" / "failure_visualizations"
SCENARIOS_DIR = ROOT / "outputs" / "scenarios" / "driving"

CLASS_NAMES = {
    0: "car",
    1: "motorcycle",
    2: "rider",
    3: "person",
    4: "bus",
    5: "truck",
    6: "auto_rickshaw",
}

STAGE_EXPLANATIONS = {
    "initialize_campaign": "Load or create the campaign record and recover any saved iteration history.",
    "select_domain_adapter": "Select the adapter that connects the shared workflow to the IDD-AW dataset and detector services.",
    "validate_configuration": "Check the configured dataset split, labels, checkpoint, and requested driving transformations.",
    "load_detector": "Load the configured YOLO detector once so it can process source and transformed images.",
    "generate_scenarios": "Choose source images and create the requested adverse-condition versions.",
    "run_inference": "Run YOLO on each source image and its transformed counterpart.",
    "analyze_failures": "Match detections to available labels and record possible misses, false detections, or box errors.",
    "vlm_adjudication": "Optionally ask a configured vision-language model to review candidate failures.",
    "persist_hard_cases": "Optionally store eligible, adjudicated examples in the configured hard-case store.",
    "evaluate_results": "Calculate paired, per-image diagnostic counts and metrics for labeled source/transformed pairs.",
    "regression_gate": "Optionally compare supplied benchmark reports; this is skipped when compatible reports are absent.",
    "adaptive_decision": "Use the recorded objective and evidence to choose one supported condition for the next iteration.",
    "validate_adaptive_decision": "Confirm the selected condition belongs to this campaign and is supported by its adapter.",
    "summarize_iteration": "Persist the iteration summary, evidence, status, and any warnings or errors.",
    "next_iteration": "Advance the iteration counter and route back to scenario generation.",
    "record_failed_iteration": "Persist a failed iteration and its available error details.",
    "finalize_campaign": "Write the final report and mark the campaign's outcome.",
}

# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="PERCEPTRON | Agentic Driving Perception",
    page_icon="🚗",
    layout="wide",
)

st.markdown(
    """
    <style>
    :root {
        --bg: #dfeeff;
        --panel: #edf6ff;
        --panel-strong: #f5faff;
        --panel-soft: #e9f3ff;
        --line: rgba(50, 90, 140, 0.18);
        --text: #111827;
        --muted: #374151;
        --accent: #47b3ff;
        --accent-2: #00cfe3;
        --ok: #2ecc71;
        --warn: #f4c96d;
        --danger: #ff7a7a;
    }
    html, body, [data-testid="stAppViewContainer"] {
        background: linear-gradient(180deg, #dfeeff 0%, #d9ebff 100%);
        color: var(--text);
    }
    .block-container {
        padding-top: 1.25rem;
        padding-bottom: 2rem;
        max-width: 1600px;
    }
    .stApp {
        background: linear-gradient(180deg, #dfeeff 0%, #d9ebff 100%);
    }
    [data-testid="stMetric"] {
        background: linear-gradient(180deg, rgba(255, 255, 255, 0.38), rgba(230, 240, 255, 0.9));
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 14px 16px;
        box-shadow: 0 12px 30px rgba(0,0,0,0.07);
    }
    [data-testid="stMetricLabel"] {
        color: #111827;
        font-size: 0.78rem;
        letter-spacing: 0.04em;
        text-transform: uppercase;
    }
    [data-testid="stMetricValue"] {
        color: #111827;
        font-size: 1.55rem;
        font-weight: 700;
    }
    [data-testid="stMetricDelta"] {
        color: #374151;
        font-size: 0.72rem;
    }
    .metric-card {
        background: rgba(255, 255, 255, 0.32);
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 1rem 1.1rem;
        box-shadow: 0 10px 25px rgba(0,0,0,0.06);
        min-height: 118px;
    }
    .metric-label {
        font-size: 0.72rem;
        color: #111827;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .metric-value {
        font-size: 1.7rem;
        font-weight: 700;
        margin-top: 0.5rem;
        color: #111827;
    }
    .metric-footnote {
        color: #374151;
        font-size: 0.75rem;
        margin-top: 0.4rem;
    }
    .section-shell {
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid var(--line);
        border-radius: 18px;
        padding: 1.15rem 1.2rem;
        margin-top: 1rem;
        box-shadow: 0 10px 25px rgba(0,0,0,0.06);
    }
    .title-shadow {
        color: #111827;
        text-shadow: 0 0 24px rgba(71, 179, 255, 0.12);
    }
    .subtitle {
        color: #1f2937;
        font-size: 1.05rem;
        margin-top: -0.25rem;
    }
    .status-pill {
        display: inline-block;
        border-radius: 999px;
        padding: 0.35rem 0.7rem;
        background: rgba(71, 179, 255, 0.12);
        border: 1px solid rgba(71, 179, 255, 0.22);
        color: #111827;
        font-size: 0.74rem;
        letter-spacing: 0.06em;
        text-transform: uppercase;
    }
    .workflow-grid {
        display: grid;
        grid-template-columns: repeat(auto-fit, minmax(210px, 1fr));
        gap: 8px;
        margin: 12px 0 20px;
    }
    .workflow-stage {
        border: 1px solid rgba(50, 90, 140, 0.2);
        border-radius: 12px;
        padding: 10px 12px;
        min-height: 70px;
        background: rgba(255,255,255,0.14);
        color: rgba(17, 24, 39, 0.88);
    }
    .workflow-stage.running {
        border: 1px solid rgba(71, 179, 255, 0.8);
        color: inherit;
        background: rgba(71, 179, 255, 0.12);
        box-shadow: 0 0 12px rgba(71, 179, 255, 0.18);
    }
    .workflow-stage.completed {
        border-color: rgba(46, 204, 113, 0.5);
        background: rgba(46, 204, 113, 0.08);
    }
    .workflow-stage.failed {
        border-color: rgba(255,122,122,0.7);
        background: rgba(255,122,122,0.08);
    }
    .workflow-stage.skipped, .workflow-stage.not_applicable {
        color: rgba(17, 24, 39, 0.72);
        border-style: dashed;
    }
    .workflow-stage-title { font-weight: 650; font-size: 0.92rem; }
    .workflow-stage-state { font-size: 0.76rem; margin-top: 5px; opacity: 0.8; }
    @keyframes stage-pulse {
        50% { box-shadow: 0 0 22px rgba(92, 200, 255, 0.28); }
    }
    .stTabs [role="tablist"] {
        gap: 0.5rem;
    }
    .stTabs [role="tab"] {
        padding: 0.7rem 1rem;
        border-radius: 10px 10px 0 0;
        background: rgba(255, 255, 255, 0.18);
        border: 1px solid var(--line);
        color: #111827;
    }
    .stTabs [role="tab"][aria-selected="true"] {
        background: linear-gradient(180deg, rgba(71, 179, 255, 0.18), rgba(255,255,255,0.12));
        color: #111827;
        border-bottom: 1px solid rgba(71, 179, 255, 0.6);
    }
    .bordered-panel {
        border: 1px solid var(--line);
        border-radius: 14px;
        padding: 0.75rem 0.9rem;
        background: rgba(255, 255, 255, 0.12);
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def generate_campaign_id() -> str:
    now = datetime.now()
    return f"iddaw_{now.strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:6]}"


@st.cache_data
def get_project_overview():
    root = ROOT
    summary = {
        "train_images": sum(
            1 for p in (DATASET / "images" / "train").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ),
        "val_images": sum(
            1 for p in (DATASET / "images" / "val").glob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}
        ),
        "class_names": list(CLASS_NAMES.values()),
        "checkpoint": "iddaw_yolov8m_baseline/weights/best.pt",
        "candidate_checkpoints": sorted(str(p.relative_to(root)) for p in root.rglob("*.pt")),
    }

    baseline_file = root / "experiments" / "domain2_driving" / "baseline_eval.json"
    if baseline_file.exists():
        with open(baseline_file, "r", encoding="utf-8") as handle:
            baseline_data = json.load(handle)
            overall = baseline_data.get("overall", {})
            summary["baseline"] = {
                "precision": float(overall.get("precision", 0.0)),
                "recall": float(overall.get("recall", 0.0)),
                "mAP50": float(overall.get("mAP50", 0.0)),
                "mAP50_95": float(overall.get("mAP50_95", 0.0)),
            }
    else:
        summary["baseline"] = {"precision": 0.0, "recall": 0.0, "mAP50": 0.0, "mAP50_95": 0.0}

    dashboard_campaigns = root / "artifacts" / "dashboard_campaigns"
    agent_campaigns = root / "artifacts" / "agent_campaigns"
    campaign_count = 0
    completed_count = 0
    for campaign_dir in list(dashboard_campaigns.iterdir()) + list(agent_campaigns.iterdir()):
        if campaign_dir.is_dir():
            campaign_count += 1
            status_file = campaign_dir / "metadata" / "dashboard_status.json"
            if status_file.exists():
                try:
                    if json.loads(status_file.read_text(encoding="utf-8")).get("status") == "completed":
                        completed_count += 1
                except Exception:
                    pass

    hard_case_db = root / "dataset" / "hard_cases" / "hard_cases.db"
    verified_hard_cases = 0
    if hard_case_db.exists():
        import sqlite3
        try:
            conn = sqlite3.connect(str(hard_case_db))
            tables = conn.execute("SELECT name FROM sqlite_master WHERE type='table'").fetchall()
            conn.close()
            verified_hard_cases = 0 if not tables else 0
        except Exception:
            verified_hard_cases = 0

    summary["total_campaigns"] = campaign_count
    summary["completed_campaigns"] = completed_count
    summary["verified_hard_cases"] = verified_hard_cases
    return summary


st.title("PERCEPTRON — Agentic Driving Perception Robustness Platform")
st.markdown("<div class='subtitle'><em>Autonomous adverse-condition testing, failure discovery and robustness improvement using IDD-AW.</em></div>", unsafe_allow_html=True)
st.caption("Operational overview of the IDD-AW perception testbed, campaign execution, and robustness diagnostics.")

overview = get_project_overview()
with st.container():
    overview_cols = st.columns(5)
    overview_cols[0].markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Training images</div>
            <div class="metric-value">{overview['train_images']:,}</div>
            <div class="metric-footnote">IDD-AW training split</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    overview_cols[1].markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Validation images</div>
            <div class="metric-value">{overview['val_images']:,}</div>
            <div class="metric-footnote">IDD-AW validation split</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    overview_cols[2].markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Object classes</div>
            <div class="metric-value">{len(overview['class_names'])}</div>
            <div class="metric-footnote">{', '.join(overview['class_names'])}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    overview_cols[3].markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Campaigns</div>
            <div class="metric-value">{overview['total_campaigns']}</div>
            <div class="metric-footnote">{overview['completed_campaigns']} completed</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    overview_cols[4].markdown(
        f"""
        <div class="metric-card">
            <div class="metric-label">Verified hard cases</div>
            <div class="metric-value">{overview['verified_hard_cases']}</div>
            <div class="metric-footnote">Candidate cases stored locally</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

baseline = overview["baseline"]
with st.container():
    baseline_cols = st.columns(5)
    baseline_cols[0].metric("Baseline Precision", f"{baseline['precision'] * 100:.2f}%")
    baseline_cols[1].metric("Baseline Recall", f"{baseline['recall'] * 100:.2f}%")
    baseline_cols[2].metric("Baseline mAP@50", f"{baseline['mAP50'] * 100:.2f}%")
    baseline_cols[3].metric("Baseline mAP@50-95", f"{baseline['mAP50_95'] * 100:.2f}%")
    baseline_cols[4].metric("Candidate checkpoints", len(overview['candidate_checkpoints']))

st.caption(f"Active baseline checkpoint: `{overview['checkpoint']}`")
st.caption(f"Available model checkpoints discovered: {', '.join(overview['candidate_checkpoints'])}")

st.warning(
    "Baseline evaluation metrics are reported from the project’s saved benchmark JSON and are kept separate from current campaign diagnostics. "
    "Campaign metrics reflect the selected run and may be provisional when annotation eligibility is uncertain."
)

st.markdown("## Section A — Overview")

# --------------------------------------------------
# 3. MODEL & DATASET UTILITIES
# --------------------------------------------------

@st.cache_resource
def load_model(checkpoint_path: str):
    return YOLO(checkpoint_path)

def get_validation_images():
    if not IMAGE_DIR.exists():
        return []
    images = []
    for ext in ["*.jpg", "*.jpeg", "*.png"]:
        images.extend(IMAGE_DIR.glob(ext))
    return sorted(images)

def get_ground_truth(image_path: Path):
    label_path = LABEL_DIR / f"{image_path.stem}.txt"
    image = cv2.imread(str(image_path))
    if image is None:
        return None, pd.DataFrame()
    height, width = image.shape[:2]
    detections = []
    if label_path.exists():
        with open(label_path, "r") as file:
            for line in file:
                values = line.strip().split()
                if len(values) != 5:
                    continue
                class_id = int(float(values[0]))
                x_center, y_center, box_width, box_height = map(float, values[1:])
                x1 = int((x_center - box_width / 2) * width)
                y1 = int((y_center - box_height / 2) * height)
                x2 = int((x_center + box_width / 2) * width)
                y2 = int((y_center + box_height / 2) * height)

                label_name = CLASS_NAMES.get(class_id, str(class_id))
                detections.append({
                    "Class": label_name,
                    "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                })
                cv2.rectangle(image, (x1, y1), (x2, y2), (0, 255, 0), 2)
                cv2.putText(
                    image, label_name, (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 2,
                )
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image, pd.DataFrame(detections)

def apply_simple_weather(image: np.ndarray, effect: str, severity: float = 0.5) -> np.ndarray:
    """Zero-cost local visual adverse transform for interactive testing."""
    img = image.copy()
    h, w = img.shape[:2]
    if effect == "fog":
        haze = np.full_like(img, 230, dtype=np.uint8)
        strength = min(0.85, 0.2 + severity * 0.6)
        blended = cv2.addWeighted(img, 1.0 - strength, haze, strength, 0)
        return blended
    elif effect == "rain":
        overlay = np.zeros_like(img)
        count = int(100 + severity * 500)
        for _ in range(count):
            x = np.random.randint(0, w)
            y = np.random.randint(0, h)
            length = int(10 + severity * 20)
            cv2.line(overlay, (x, y), (max(0, x - 3), min(h - 1, y + length)), (200, 210, 220), 1)
        overlay = cv2.GaussianBlur(overlay, (3, 3), 0.5)
        return cv2.addWeighted(img, 0.9, overlay, 0.35, 0)
    elif effect == "glare":
        cx, cy = int(w * 0.6), int(h * 0.4)
        radius = int(min(w, h) * (0.2 + severity * 0.3))
        overlay = np.zeros_like(img)
        cv2.circle(overlay, (cx, cy), radius, (255, 255, 255), -1)
        overlay = cv2.GaussianBlur(overlay, (101, 101), 0)
        return cv2.addWeighted(img, 0.85, overlay, 0.5, 0)
    elif effect == "low light":
        gamma = max(1.2, 1.0 + severity * 1.5)
        inv_gamma = 1.0 / gamma
        table = np.array([((i / 255.0) ** inv_gamma) * 255 for i in range(256)]).astype("uint8")
        dark = cv2.LUT(img, table)
        scale = max(0.3, 1.0 - severity * 0.7)
        return cv2.convertScaleAbs(dark, alpha=scale, beta=0)
    elif effect == "occlusion":
        cv2.ellipse(img, (w // 3, h // 2), (int(w * 0.12), int(h * 0.08)), 30, 0, 360, (60, 60, 60), -1)
        cv2.ellipse(img, (int(w * 0.7), int(h * 0.4)), (int(w * 0.08), int(h * 0.06)), -20, 0, 360, (70, 70, 70), -1)
        return img
    return img

# --------------------------------------------------
# 4. SIDEBAR CAMPAIGN CONFIGURATION
# --------------------------------------------------

st.sidebar.title("Legacy Benchmark / Lab View")
st.sidebar.caption(
    "The controls here affect the interactive panels below, not Campaign Runner. "
    "Use Campaign Runner for saved multi-iteration graph campaigns."
)

objective = st.sidebar.selectbox(
    "Testing Objective",
    [
        "Evaluate perception failures",
        "Improve robustness under adverse conditions",
    ],
    help="Switches between the legacy benchmark/lab view and the legacy file gallery below.",
)

confidence = st.sidebar.slider(
    "YOLO Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05,
    help="Used by the single-image Perception Lab; Campaign Runner has its own confidence setting.",
)

st.sidebar.divider()
st.sidebar.markdown("**Active Perception Pipeline**")
st.sidebar.write("Model: YOLOv8m (IDD-AW Trained)")
st.sidebar.write(f"Checkpoint: `{CHECKPOINT.name}`")
st.sidebar.write("Interactive Lab inference: CPU")

# --------------------------------------------------
# 5. HEADER
# --------------------------------------------------

st.title("🚗 PERCEPTRON")
st.subheader("Closed-Loop Agentic Perception Stress-Testing")
st.markdown(
    "Perceptron tests an IDD-AW driving detector on original images and "
    "generated adverse-condition versions, compares their detections with "
    "available labels, and uses recorded evidence to choose a supported "
    "condition for the next iteration."
)
st.info(
    "**Test → Observe → Evaluate → Adapt → Test again.** "
    "A campaign reveals diagnostic behavior on its sampled images; it does not, "
    "by itself, prove overall model accuracy or improvement."
)


def _api_get(path: str, *, timeout: float = 4.0) -> dict:
    response = requests.get(f"{API_BASE_URL}{path}", timeout=timeout)
    if not response.ok:
        try:
            detail = response.json().get("error", response.text)
        except requests.JSONDecodeError:
            detail = response.text
        raise RuntimeError(f"Campaign API returned HTTP {response.status_code}: {detail}")
    return response.json()


def _api_post(path: str, payload: dict, *, timeout: float = 45.0) -> dict:
    response = requests.post(f"{API_BASE_URL}{path}", json=payload, timeout=timeout)
    if not response.ok:
        try:
            detail = response.json().get("error", response.text)
        except requests.JSONDecodeError:
            detail = response.text
        raise RuntimeError(f"Campaign API returned HTTP {response.status_code}: {detail}")
    return response.json()


def _campaign_configuration_form() -> tuple[dict | None, str | None]:
    campaign_id_key = "new_campaign_id"
    if campaign_id_key not in st.session_state or not st.session_state[campaign_id_key]:
        st.session_state[campaign_id_key] = generate_campaign_id()

    with st.form("iddaw_campaign_configuration"):
        st.markdown("#### Adaptive LangGraph Agent Campaign")
        st.caption(
            "The workflow compares YOLO detections on source and transformed images, "
            "then uses the paired diagnostic evidence and campaign objective to select "
            "a supported condition for the next iteration."
        )
        st.caption("Domain: Autonomous driving (IDD-AW). Device: CPU (fixed for this dashboard).")
        objective_labels = {
            "Improve robustness": "improve_robustness",
            "Discover failures": "discover_failures",
        }
        objective_label = st.selectbox(
            "Campaign objective",
            list(objective_labels),
            help=(
                "Improve robustness prioritizes supported conditions with measured "
                "paired degradation; Discover failures prioritizes new or repeated "
                "candidate failure patterns."
            ),
        )
        max_iters = st.number_input(
            "Maximum iterations", min_value=1, max_value=100, value=10,
            help="Upper limit on test/evaluate/adapt rounds. More iterations take longer.",
        )
        image_count = st.number_input(
            "Images per iteration", min_value=1, max_value=32, value=1,
            help="Number of validation images sampled for each requested condition.",
        )
        selected_transforms = st.multiselect(
            "Initial transformations",
            options=list(DrivingAdapter.transformations),
            default=["fog", "rain"],
            help=(
                "Conditions used in the first iteration. Choices are restricted to "
                "transformations supported by the DrivingAdapter; later conditions "
                "are selected by the adaptive policy."
            ),
        )
        left, right = st.columns(2)
        with left:
            severity = st.slider(
                "Initial severity", min_value=0.1, max_value=1.0, value=0.5, step=0.1,
                help="Controls the intensity of supported generated conditions; later severity may be adjusted by policy.",
            )
            seed = st.number_input(
                "Random seed", min_value=0, max_value=4_294_967_295, value=42,
                help="Controls deterministic choices where the workflow uses randomness; it does not guarantee bit-for-bit reproducibility across environments.",
            )
        with right:
            confidence_threshold = st.slider(
                "YOLO confidence threshold",
                min_value=0.01,
                max_value=0.95,
                value=0.25,
                step=0.01,
                help="YOLO predictions below this confidence are filtered before matching.",
            )
            iou_threshold = st.slider(
                "YOLO overlap / NMS threshold",
                min_value=0.05,
                max_value=0.95,
                value=0.45,
                step=0.05,
                help="Controls suppression of overlapping YOLO predictions. Paired diagnostic matching uses its own fixed IoU threshold.",
            )
            st.text_input("Campaign ID", key=campaign_id_key)
        st.text_input(
            "Dataset configuration", value="configs/domain2_idd.yaml", disabled=True,
            help="Fixed IDD-AW dataset configuration. The backend validates the validation split.",
        )
        st.text_input(
            "Detector checkpoint",
            value="iddaw_yolov8m_baseline/weights/best.pt",
            disabled=True,
            help="Fixed IDD-AW YOLO checkpoint used by this dashboard campaign.",
        )
        st.caption("Campaign artifacts are saved under `artifacts/dashboard_campaigns/<campaign_id>/`.")
        validate_clicked, start_clicked = st.columns(2)
        with validate_clicked:
            validate = st.form_submit_button(
                "Validate configuration",
                help="Check campaign settings and local dataset/checkpoint prerequisites before running.",
            )
        with start_clicked:
            start = st.form_submit_button(
                "Start campaign",
                type="primary",
                help="Launch the configured shared-graph workflow in the local backend.",
            )

    config = {
        "campaign_id": st.session_state[campaign_id_key].strip(),
        "domain": "driving",
        "objective": objective_labels[objective_label],
        "max_iterations": int(max_iters),
        "dataset_config": "configs/domain2_idd.yaml",
        "dataset_split": "val",
        "transformations": selected_transforms,
        "images_per_iteration": int(image_count),
        "seed": int(seed),
        "severity": float(severity),
        "checkpoint_path": "iddaw_yolov8m_baseline/weights/best.pt",
        "domain_options": {
            "device": "cpu",
            "conf_threshold": float(confidence_threshold),
            "iou_threshold": float(iou_threshold),
        },
    }
    if not selected_transforms:
        st.error("Select at least one supported transformation before validating or starting.")
        return None, None
    if not config["campaign_id"]:
        st.error("Campaign ID cannot be empty.")
        return None, None
    return config, "validate" if validate else "start" if start else None


def _stage_visualization(campaign: dict) -> None:
    requested = int(campaign.get("iterations_requested", 0))
    current = int(campaign.get("current_iteration", 0))
    events = sorted(campaign.get("events", []), key=lambda event: event.get("sequence") or 0)
    workflow = reduce_workflow_events(
        events,
        current_iteration=current,
        iterations_requested=requested,
    )
    active = workflow["active_stage"]
    if active:
        st.success(f"Iteration {active['iteration']} · **{active['stage_name']} is running**")
        st.write(STAGE_EXPLANATIONS.get(
            active["stage_id"],
            "The shared campaign graph is processing this stage.",
        ))
    elif campaign.get("status") in {"completed", "completed_with_errors"}:
        st.success("The LangGraph campaign has completed.")
    elif campaign.get("status") in {"failed", "completed_with_regression_failure", "completed_with_invalid_regression"}:
        st.error("The LangGraph campaign ended with a failure; inspect the error and stage details below.")
    else:
        st.info("Waiting for the backend to enter its next graph node.")

    display_iteration = min(max(current, 1), max(requested, 1))
    columns = st.columns(2)
    for index, (stage_id, label) in enumerate(WORKFLOW_STAGES):
        state = stage_status_for_iteration(workflow, display_iteration, stage_id)
        if stage_id == "initialize_campaign":
            state = stage_status_for_iteration(workflow, 0, stage_id)
        elif stage_id in {
            "select_domain_adapter",
            "validate_configuration",
            "load_detector",
        }:
            state = stage_status_for_iteration(workflow, 1, stage_id)
        elif stage_id == "next_iteration" and display_iteration > 1:
            state = stage_status_for_iteration(workflow, display_iteration - 1, stage_id)
        elif stage_id == "record_failed_iteration" and campaign.get("status") not in {"running", "interrupted"}:
            state = {
                "status": "not_applicable",
                "stage_name": label,
                "reason": "The campaign did not take the failed-iteration branch.",
            }
        status = str(state.get("status", "pending"))
        css_status = status if status in {
            "running", "completed", "failed", "skipped", "not_applicable"
        } else "pending"
        icon = {
            "running": "◉",
            "completed": "✓",
            "failed": "!",
            "skipped": "–",
            "not_applicable": "·",
            "pending": "○",
        }[css_status]
        detail = status.replace("_", " ")
        with columns[index % 2]:
            st.markdown(
                f'<div class="workflow-stage {css_status}">'
                f'<div class="workflow-stage-title">{icon} {html.escape(label)}</div>'
                f'<div class="workflow-stage-state">{html.escape(detail)}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )
    st.caption(
        "Stage states come from persisted backend `stage_started` and `stage_completed` "
        "events, not a simulated animation. ✓ completed · ◉ active · ○ pending · "
        "– skipped/not applicable · ! failed."
    )
    if active:
        completed = [
            label
            for stage_id, label in WORKFLOW_STAGES
            if stage_status_for_iteration(
                workflow, active["iteration"], stage_id
            ).get("status") == "completed"
        ]
        if completed:
            st.caption("Completed in this iteration: " + " · ".join(completed))
        st.caption(
            "Next, the graph follows its conditional route. Optional stages may be "
            "skipped, evaluation may lead to another iteration, or the final iteration "
            "may proceed directly to the report."
        )
    st.caption(f"Current graph iteration: {current} of {requested}.")


def _render_campaign_details(campaign: dict) -> None:
    iterations = campaign.get("iterations", [])
    status = str(campaign.get("status", "unknown"))
    decisions = campaign.get("adaptive_decisions", [])
    completed_iterations = sum(
        item.get("status") in {"completed", "completed_with_errors"}
        for item in iterations
    )
    requested_iterations = int(campaign.get("iterations_requested", 0))
    conditions = sorted({
        str(scenario.get("transformation"))
        for item in iterations
        for scenario in item.get("scenarios", [])
        if scenario.get("transformation")
    })
    analyses = [
        analysis
        for item in iterations
        for analysis in item.get("failure_analysis", [])
    ]
    analyzed_candidates = [
        item for item in analyses
        if isinstance(item.get("transformed_analysis"), dict)
        and isinstance(item["transformed_analysis"].get("is_failure"), bool)
    ]
    candidate_failure_count = sum(
        item["transformed_analysis"]["is_failure"]
        for item in analyzed_candidates
    )

    st.subheader("Campaign outcome and evidence")
    summary_columns = st.columns(4)
    summary_columns[0].metric("Campaign status", status.replace("_", " ").title())
    summary_columns[1].metric(
        "Completed iterations",
        f"{completed_iterations} / {requested_iterations}",
    )
    summary_columns[2].metric("Adaptive decisions", len(decisions))
    summary_columns[3].metric(
        "Candidate failures",
        str(candidate_failure_count) if analyzed_candidates else "Not available",
        help="Matcher-flagged samples only; these are not verified failures.",
    )
    st.caption(
        "Conditions observed in saved scenarios: "
        + (", ".join(conditions) if conditions else "not available yet")
        + ". Candidate failure counts are unverified diagnostics and depend on available labels."
    )

    st.subheader("Paired source vs transformed evaluation")
    metric_rows = []
    for item in iterations:
        evidence = item.get("adaptive_evidence", {})
        source = evidence.get("source", {}).get("metrics", {})
        transformed = evidence.get("transformed", {}).get("metrics", {})
        for metric in ("precision", "recall", "f1"):
            metric_rows.append({
                "Iteration": item.get("iteration"),
                "Metric": metric.upper(),
                "Source": source.get(metric),
                "Transformed": transformed.get(metric),
                "Valid pairs": evidence.get("valid_pairs", 0),
            })
    if metric_rows:
        frame = pd.DataFrame(metric_rows)
        latest_iteration = max(iterations, key=lambda item: int(item.get("iteration", 0)))
        latest_evidence = latest_iteration.get("adaptive_evidence", {})
        source_metrics = latest_evidence.get("source", {}).get("metrics", {})
        transformed_metrics = latest_evidence.get("transformed", {}).get("metrics", {})
        st.markdown(
            f"**Latest evaluated iteration: {latest_iteration.get('iteration', 'unknown')}** "
            f"({latest_evidence.get('valid_pairs', 0)} labeled source/transformed pairs)"
        )
        metric_columns = st.columns(3)
        for column, metric in zip(metric_columns, ("precision", "recall", "f1")):
            source_value = source_metrics.get(metric)
            transformed_value = transformed_metrics.get(metric)
            if isinstance(source_value, (int, float)) and isinstance(transformed_value, (int, float)):
                delta_pp = (transformed_value - source_value) * 100
                column.metric(
                    metric.upper(),
                    f"{transformed_value:.1%}",
                    f"{delta_pp:+.1f} percentage points vs source",
                    help="Displayed value is for transformed images; delta compares it with source images.",
                )
                column.caption(f"Source: {source_value:.1%} · transformed: {transformed_value:.1%}")
            else:
                column.metric(metric.upper(), "Not available")
        with st.expander("Iteration-by-iteration metrics and per-class detail"):
            if HAS_PLOTLY:
                fig = px.line(
                    frame.melt(
                        id_vars=["Iteration", "Metric", "Valid pairs"],
                        value_vars=["Source", "Transformed"],
                        var_name="Image",
                        value_name="Value",
                    ).dropna(subset=["Value"]),
                    x="Iteration",
                    y="Value",
                    color="Image",
                    facet_col="Metric",
                    markers=True,
                    title="Paired source vs transformed diagnostics (not mAP)",
                )
                st.plotly_chart(fig, use_container_width=True)
            st.dataframe(frame, use_container_width=True, hide_index=True)
            class_rows = []
            for item in iterations:
                evidence = item.get("adaptive_evidence", {})
                for class_id, class_result in evidence.get("per_class", {}).items():
                    for image_type in ("source", "transformed"):
                        class_metrics = class_result.get(image_type, {})
                        class_rows.append({
                            "Iteration": item.get("iteration"),
                            "Class ID": class_id,
                            "Image": image_type,
                            "Precision": class_metrics.get("precision"),
                            "Recall": class_metrics.get("recall"),
                            "F1": class_metrics.get("f1"),
                        })
            if class_rows:
                st.dataframe(pd.DataFrame(class_rows), use_container_width=True, hide_index=True)
        st.caption(
            "These are small-sample paired diagnostics. mAP50 and mAP50-95 are not "
            "computed by the per-image matcher and are unavailable here, not zero."
        )
    else:
        st.info("Paired metrics are not available yet. The workflow needs labeled source/transformed samples.")

    st.subheader("Adaptive testing decisions")
    if decisions:
        latest_decision = decisions[-1]
        selected = ", ".join(latest_decision.get("selected_transformations", [])) or "not recorded"
        strategy = latest_decision.get("strategy", "unknown")
        st.markdown(
            f"**Most recent recorded choice:** `{selected}` for iteration "
            f"{latest_decision.get('iteration', 'unknown')}."
        )
        st.write(latest_decision.get("reason", "No explanation was recorded."))
        st.caption(
            f"Selected severity: {latest_decision.get('severity', 'not recorded')} · "
            f"target iteration: {latest_decision.get('iteration', 'unknown')}"
        )
        strategy_description = {
            "exploration": "Exploration tests an untried supported condition.",
            "exploitation": "Exploitation prioritizes a condition with recorded degradation or failure evidence.",
        }.get(strategy, "The strategy was not recorded.")
        st.caption(
            f"{strategy_description} This is a rule-based testing choice, not evidence "
            "that the model learned or improved."
        )
        for evidence_item in latest_decision.get("evidence", []):
            st.markdown(f"- {evidence_item}")
        if latest_decision.get("evidence_sufficiency") in {"insufficient", "limited"}:
            st.warning(
                f"The policy marked this evidence as {latest_decision['evidence_sufficiency']}; "
                "treat the choice as a testing decision, not a confident conclusion."
            )
        if len(decisions) > 1:
            with st.expander("Earlier adaptive decisions"):
                for decision in decisions[:-1]:
                    st.markdown(
                        f"Iteration {decision.get('iteration')}: "
                        f"{', '.join(decision.get('selected_transformations', []))} — "
                        f"{decision.get('reason', 'No reason recorded.')}"
                    )
        with st.expander("Advanced: policy inputs and full decision record"):
            st.json(latest_decision)
            if len(decisions) > 1:
                st.json(decisions[:-1])
    elif status in {"running", "initializing"}:
        st.info("The first adaptive choice is recorded after an iteration's evaluation.")
    else:
        st.caption("No adaptive decision was recorded.")

    st.subheader("Candidate failures and annotation review")
    if analyses:
        st.warning(
            "These are candidate analyses, not confirmed failures. Transformed images "
            "inherit source labels, which may no longer fit objects hidden or changed by "
            "the transformation; visual review is required."
        )
        for item in analyses:
            scenario = item.get("scenario", {})
            transformation = scenario.get("transformation", "unknown")
            transformed_analysis = item.get("transformed_analysis")
            is_failure = (
                transformed_analysis.get("is_failure")
                if isinstance(transformed_analysis, dict) else None
            )
            status_label = (
                "candidate failure pattern"
                if is_failure is True
                else "no matcher-flagged failure"
                if is_failure is False
                else item.get("status", "analysis unavailable")
            )
            iteration_number = item.get(
                "iteration",
                scenario.get("iteration", "unknown"),
            )
            with st.expander(
                f"Iteration {iteration_number} · {transformation} · {status_label}"
            ):
                if item.get("annotation_status") == "inherited_needs_visual_review":
                    st.warning(
                        "Inherited source labels require visual review after this transformation; "
                        "do not treat them as confirmed ground truth."
                    )
                else:
                    st.warning("Ground-truth annotations are unavailable or not verified.")
                scenario_cols = st.columns(2)
                source_image = scenario.get("source_image")
                transformed_image = scenario.get("generated_image")
                if source_image and Path(source_image).is_file():
                    scenario_cols[0].image(str(source_image), caption="Original source image", use_container_width=True)
                else:
                    scenario_cols[0].caption("Original image artifact is unavailable.")
                if transformed_image and Path(transformed_image).is_file():
                    scenario_cols[1].image(
                        str(transformed_image),
                        caption=f"Generated {transformation} image",
                        use_container_width=True,
                    )
                else:
                    scenario_cols[1].caption("Transformed image artifact is unavailable.")
                st.caption(
                    f"Source: {len(item.get('source_detections') or [])} detections · "
                    f"transformed: {len(item.get('transformed_detections') or [])} detections · "
                    f"annotation status: {item.get('annotation_status', 'unavailable')}"
                )
                source_analysis = item.get("source_analysis") or {}
                transformed_analysis = transformed_analysis or {}
                st.write(
                    "Matcher findings: "
                    f"source {', '.join(source_analysis.get('failure_counts', {})) or 'none recorded'}; "
                    f"transformed {', '.join(transformed_analysis.get('failure_counts', {})) or 'none recorded'}."
                )
                with st.expander("Advanced: labels, detections, and matcher output"):
                    st.json({
                        "scenario": scenario,
                        "ground_truth": item.get("ground_truth"),
                        "source_detections": item.get("source_detections"),
                        "transformed_detections": item.get("transformed_detections"),
                        "source_analysis": item.get("source_analysis"),
                        "transformed_analysis": item.get("transformed_analysis"),
                    })
    else:
        st.caption("No candidate failure records have been persisted yet.")

    adjudications = [
        record
        for item in iterations
        for record in item.get("adjudications", [])
    ]
    if adjudications:
        statuses = sorted({
            str(record.get("adjudication_status", record.get("status", "unknown")))
            for record in adjudications
        })
        st.caption("Adjudication statuses recorded: " + ", ".join(statuses))
        if all(status in {"not_configured", "skipped", "no_failure_detected"} for status in statuses):
            st.caption("No configured VLM confirmation is present in these records.")
    else:
        st.caption("No VLM adjudication records are available for this campaign.")

    hard_cases = campaign.get("hard_cases", [])
    if hard_cases:
        stored_cases = sum(record.get("status") == "stored" for record in hard_cases)
        st.caption(
            f"Hard-case storage records: {stored_cases} stored of {len(hard_cases)} "
            "(stored records are not human-approved annotations)."
        )
        with st.expander("Advanced: hard-case storage records"):
            st.json(hard_cases)
    else:
        st.caption("No hard-case records are available in this campaign response.")

    final_report = campaign.get("final_report") or {}
    if final_report.get("errors") or final_report.get("warnings") or campaign.get("error"):
        with st.expander("Campaign warnings and errors"):
            st.json({
                "errors": final_report.get("errors", []),
                "warnings": final_report.get("warnings", []),
                "backend_error": campaign.get("error"),
            })
    if final_report:
        st.download_button(
            "Download final campaign report",
            data=json.dumps(final_report, indent=2, ensure_ascii=False),
            file_name=f"{campaign.get('campaign_id', 'campaign')}_final_report.json",
            mime="application/json",
        )

    with st.expander("Advanced: configuration, iteration history, and full report"):
        st.json({
            "configuration": campaign.get("configuration"),
            "dataset_info": campaign.get("dataset_info"),
            "iterations": iterations,
            "final_report": campaign.get("final_report"),
            "backend_error": campaign.get("error"),
        })
    with st.expander("Advanced: recent backend events and node identifiers"):
        event_rows = []
        for event in campaign.get("events", [])[-30:]:
            row = {
                key: value
                for key, value in event.items()
                if key != "payload"
            }
            row["payload"] = json.dumps(event.get("payload", {}), sort_keys=True, default=str)
            event_rows.append(row)
        st.dataframe(pd.DataFrame(event_rows), use_container_width=True, hide_index=True)


def _render_live_campaign(campaign_id: str, *, poll: bool) -> None:
    @st.fragment(run_every=1 if poll else None)
    def render() -> None:
        try:
            campaign = _api_get(f"/api/v1/campaigns/{campaign_id}")
        except (requests.RequestException, RuntimeError) as exc:
            st.error(f"Could not refresh campaign state: {exc}")
            return
        status = campaign.get("status", "unknown")
        iteration = int(campaign.get("current_iteration", 0))
        requested = int(campaign.get("iterations_requested", 0))
        st.markdown(f"### Campaign `{campaign_id}` · {status.replace('_', ' ').title()}")
        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Objective", str(campaign.get("configuration", {}).get("objective", "Unavailable")))
        col2.metric("Iteration", f"{min(iteration, requested)} / {requested}")
        col3.metric("Dataset split", str(campaign.get("dataset_info", {}).get("split", "Loading")))
        col4.metric(
            "Checkpoint",
            Path(campaign.get("dataset_info", {}).get("checkpoint_path", "Loading")).name,
        )
        if requested:
            completed_iterations = len(campaign.get("iterations", []))
            st.progress(
                min(1.0, completed_iterations / requested),
                text=(
                    f"{completed_iterations} of {requested} iterations completed"
                    if status not in {"running", "initializing", "interrupted"}
                    else f"{completed_iterations} of {requested} complete · iteration {iteration} in progress"
                ),
            )
        started = campaign.get("started_at")
        if started:
            try:
                elapsed = datetime.now(timezone.utc) - datetime.fromisoformat(started)
                st.caption(
                    f"Started {started} · elapsed {str(elapsed).split('.')[0]} · "
                    f"campaign status is persisted by the backend"
                )
            except ValueError:
                st.caption(f"Started {started}")
        if campaign.get("error"):
            st.error(campaign["error"].get("message", str(campaign["error"])))
        _stage_visualization(campaign)
        _render_campaign_details(campaign)
    render()


st.divider()
st.header("SECTION C — Adaptive LangGraph Agent Campaign")
st.markdown(
    "This runner tests the IDD-AW detector on original images and generated adverse "
    "conditions, compares detections with available labels, and uses the resulting "
    "evidence to choose what to test next. It helps reveal possible weaknesses in the "
    "sampled images; it does not train a model or prove an overall accuracy change."
)
try:
    api_health = _api_get("/api/v1/health")
    campaign_list = _api_get("/api/v1/campaigns").get("campaigns", [])
except (requests.RequestException, RuntimeError) as exc:
    api_health = None
    campaign_list = []
    st.error(
        f"Campaign backend is unavailable: {exc}. Start it in a separate terminal with "
        "`python -m src.dashboard.campaign_service`. The Streamlit page needs this local "
        "API for validation, campaign execution, event updates, history, and reports."
    )

if api_health:
    st.success(
        f"Campaign API connected · local driving service · contract v{api_health.get('api_version')}"
    )
    config, requested_action = _campaign_configuration_form()
    if requested_action and config:
        endpoint = (
            "/api/v1/campaigns/validate"
            if requested_action == "validate"
            else "/api/v1/campaigns"
        )
        try:
            result = _api_post(endpoint, config)
            if requested_action == "validate":
                st.session_state["validated_campaign"] = result
                st.success(
                    f"Configuration valid: {result['dataset_info']['image_count']} "
                    f"{result['dataset_info']['split']} images and "
                    f"{result['dataset_info']['label_count']} label files discovered."
                )
                with st.expander("Validated dataset and campaign settings"):
                    st.write(
                        f"Dataset split: `{result['dataset_info']['split']}` · "
                        f"images: {result['dataset_info']['image_count']} · "
                        f"label files: {result['dataset_info']['label_count']} · "
                        f"unlabeled images: {result['dataset_info'].get('unlabeled_image_count', 'not reported')}"
                    )
                    st.json(result["configuration"])
            else:
                if not result.get("campaign_id"):
                    result["campaign_id"] = generate_campaign_id()
                st.session_state["new_campaign_id"] = generate_campaign_id()
                st.session_state["active_campaign_id"] = result["campaign_id"]
                st.success(f"Campaign {result['campaign_id']} started in the background.")
                st.rerun()
        except (requests.RequestException, RuntimeError, KeyError) as exc:
            st.error(f"Could not {requested_action} campaign: {exc}")

    existing_ids = [item["campaign_id"] for item in campaign_list if item.get("campaign_id")]
    active_id = st.session_state.get("active_campaign_id")
    running_campaign = next(
        (item for item in campaign_list if item.get("status") == "running"),
        None,
    )
    if not active_id and running_campaign:
        active_id = running_campaign["campaign_id"]
        st.session_state["active_campaign_id"] = active_id
    if existing_ids:
        st.subheader("Campaign history")
        st.caption("Select a saved campaign to reopen its persisted status, metrics, decisions, images, and report.")
        selected_campaign = st.selectbox(
            "Open persisted campaign",
            existing_ids,
            index=existing_ids.index(active_id) if active_id in existing_ids else 0,
            format_func=lambda campaign_id: (
                f"{campaign_id} · "
                f"{next(item.get('status', 'unknown') for item in campaign_list if item['campaign_id'] == campaign_id)}"
            ),
            key="campaign_history_selector",
        )
        if st.button("Open selected campaign"):
            st.session_state["active_campaign_id"] = selected_campaign
            st.rerun()
    if active_id:
        try:
            status_preview = _api_get(f"/api/v1/campaigns/{active_id}")
            polling = status_preview.get("status") in {"running", "initializing"}
            _render_live_campaign(active_id, poll=polling)
            if status_preview.get("status") == "interrupted":
                st.warning(
                    "The backend stopped during this campaign. Completed iteration history is "
                    "preserved, and the graph can resume from the next persisted iteration."
                )
                if st.button("Resume interrupted campaign"):
                    try:
                        resumed = _api_post(
                            f"/api/v1/campaigns/{active_id}/resume",
                            status_preview["configuration"],
                        )
                        st.session_state["active_campaign_id"] = resumed["campaign_id"]
                        st.rerun()
                    except (requests.RequestException, RuntimeError) as exc:
                        st.error(f"Could not resume campaign: {exc}")
        except (requests.RequestException, RuntimeError) as exc:
            st.error(f"Could not open campaign {active_id}: {exc}")
    st.caption(
        "Pause and cancel are intentionally unavailable: the current graph has no safe "
        "interrupt/checkpoint boundary inside detector inference. A backend restart preserves "
        "completed iterations and exposes a resume action for interrupted campaigns. "
        "Resume requires the original campaign ID and exactly matching saved configuration."
    )
else:
    st.info("Start the local campaign API to enable validated, persistent campaign execution.")

st.divider()

# --------------------------------------------------
# 6. OBJECTIVE-DRIVEN VIEW RENDERING
# --------------------------------------------------

if objective == "Evaluate perception failures":
    st.info(
        "This view contains the saved stress-benchmark summary and a separate, single-image "
        "interactive test. Benchmark values are read from the existing CSV; they are not "
        "the metrics of the campaign currently shown above."
    )

    # --- Section: Stress Benchmark Results ---
    st.header("SECTION F — IDD-AW Reference Robustness Benchmark")
    st.caption(
        "Review results from the existing benchmark CSV. A benchmark summary is distinct "
        "from the small paired diagnostics produced by Campaign Runner."
    )
    if DRIVING_BENCHMARK_CSV.exists():
        df_bench = pd.read_csv(DRIVING_BENCHMARK_CSV)

        # Highlight top degradation metrics
        col_m1, col_m2, col_m3, col_m4 = st.columns(4)
        clean_row = df_bench[df_bench["Condition"].str.contains("Baseline", case=False)]
        clean_map = float(clean_row["mAP50"].iloc[0]) if not clean_row.empty else None
        worst_map_row = df_bench.sort_values(by="Delta_mAP50").iloc[0]
        worst_rec_row = df_bench.sort_values(by="Delta_Recall").iloc[0]

        with col_m1:
            st.metric(
                "Baseline Clean mAP50",
                f"{clean_map * 100:.1f}%" if clean_map is not None else "Unavailable",
                help="Unavailable when the CSV has no baseline row; no fallback metric is substituted.",
            )
        with col_m2:
            st.metric(
                "Worst mAP Drop",
                f"{worst_map_row['Delta_mAP50'] * 100:.1f}%",
                f"{worst_map_row['Condition']} (sev {worst_map_row['Severity']})",
                delta_color="inverse",
            )
        with col_m3:
            st.metric(
                "Worst Recall Drop",
                f"{worst_rec_row['Delta_Recall'] * 100:.1f}%",
                f"{worst_rec_row['Condition']} (sev {worst_rec_row['Severity']})",
                delta_color="inverse",
            )
        with col_m4:
            total_misses = int(df_bench["Total_FN"].max())
            st.metric("Peak Missed Objects", f"{total_misses:,}", "False Negatives", delta_color="inverse")

        # Visualization Chart
        st.markdown("#### Performance Degradation Across Environmental Slices")
        df_plot = df_bench.copy()
        df_plot["Slice"] = df_plot["Condition"] + " (sev " + df_plot["Severity"].astype(str) + ")"
        df_plot["mAP50 (%)"] = (df_plot["mAP50"] * 100).round(2)
        df_plot["Delta mAP50 (%)"] = (df_plot["Delta_mAP50"] * 100).round(2)

        if HAS_PLOTLY:
            fig = px.bar(
                df_plot,
                x="Slice",
                y="Delta mAP50 (%)",
                color="Delta mAP50 (%)",
                color_continuous_scale="Reds_r",
                title="mAP50 Delta Loss vs Clean Baseline",
                text="Delta mAP50 (%)",
            )
            fig.update_layout(xaxis_tickangle=-45)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.bar_chart(df_plot.set_index("Slice")["Delta mAP50 (%)"])

        with st.expander("🔍 View Complete Benchmark Summary Table"):
            st.dataframe(df_bench, use_container_width=True, hide_index=True)
    else:
        st.warning("Stress benchmark summary CSV not found in `outputs/stress_benchmark/driving/`.")

    st.divider()

    # --- Section: Interactive Perception Lab ---
    st.header("SECTION B — Single Image Testing")
    st.write(
        "Choose one validation image, generate a local visual transformation, and run YOLO "
        "on that image. This interactive test does not launch a campaign or calculate "
        "paired precision/recall/F1."
    )

    images = get_validation_images()
    if not images:
        st.warning(
            "No validation images were found at the dataset location configured for this "
            "dashboard. Check `configs/domain2_idd.yaml` and the local dataset files."
        )
        st.stop()

    col_sel1, col_sel2, col_sel3 = st.columns([2, 1, 1])
    with col_sel1:
        selected_image = st.selectbox(
            "Select Validation Image",
            images,
            format_func=lambda p: p.name,
        )
    with col_sel2:
        condition_to_apply = st.selectbox(
            "Single-image visual transformation",
            ["Clean (Original)", "fog", "rain", "glare", "low light", "occlusion"],
            help="This local Perception Lab transform is separate from campaign scenario generation.",
        )
    with col_sel3:
        severity_val = st.slider(
            "Severity Level", 0.1, 1.0, 0.6, step=0.1,
            help="Intensity used by the selected Perception Lab visual transformation.",
        )

    run_inference = st.button("🚀 Run Stress Perception", type="primary", use_container_width=True)

    if run_inference:
        with st.spinner("Processing scenario and executing perception model..."):
            model = load_model(str(CHECKPOINT))
            src_bgr = cv2.imread(str(selected_image))

            if condition_to_apply != "Clean (Original)":
                corrupted_bgr = apply_simple_weather(src_bgr, condition_to_apply, severity_val)
            else:
                corrupted_bgr = src_bgr

            corrupted_rgb = cv2.cvtColor(corrupted_bgr, cv2.COLOR_BGR2RGB)
            clean_rgb = cv2.cvtColor(src_bgr, cv2.COLOR_BGR2RGB)

            # Inference on degraded image
            res = model.predict(source=corrupted_bgr, conf=confidence, imgsz=640, device="cpu", verbose=False)[0]
            pred_rgb = cv2.cvtColor(res.plot(), cv2.COLOR_BGR2RGB)
            gt_image, gt_df = get_ground_truth(selected_image)

            # Build prediction table
            pred_rows = []
            for box in res.boxes:
                cls_id = int(box.cls[0].item())
                pred_rows.append({
                    "Class": res.names[cls_id],
                    "Confidence": round(float(box.conf[0].item()), 3),
                    "x1": round(float(box.xyxy[0][0].item()), 1),
                    "y1": round(float(box.xyxy[0][1].item()), 1),
                    "x2": round(float(box.xyxy[0][2].item()), 1),
                    "y2": round(float(box.xyxy[0][3].item()), 1),
                })
            pred_df = pd.DataFrame(pred_rows)

            st.session_state["stress_result"] = {
                "clean": clean_rgb,
                "corrupted": corrupted_rgb,
                "predicted": pred_rgb,
                "gt_image": gt_image,
                "pred_df": pred_df,
                "gt_df": gt_df,
                "gt_available": (LABEL_DIR / f"{selected_image.stem}.txt").is_file(),
                "condition": condition_to_apply,
                "image_name": selected_image.name,
            }

    if "stress_result" in st.session_state:
        sr = st.session_state["stress_result"]
        st.subheader(f"Results for `{sr['image_name']}` | Condition: **{sr['condition'].upper()}**")
        st.caption(
            "Ground-truth boxes come from the source image's labels. For a transformed image, "
            "those labels are inherited and may not accurately match visibility after the change."
        )

        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Clean Source Image**")
            st.image(sr["clean"], use_container_width=True)
        with c2:
            st.markdown(f"**Stress-Injected Image ({sr['condition']})**")
            st.image(sr["corrupted"], use_container_width=True)
        with c3:
            st.markdown("**YOLO Detections**")
            st.image(sr["predicted"], use_container_width=True)

        sc1, sc2 = st.columns(2)
        with sc1:
            st.metric("YOLO detections on shown condition", len(sr["pred_df"]))
            if not sr["pred_df"].empty:
                st.dataframe(sr["pred_df"], use_container_width=True, hide_index=True)
            else:
                st.warning("Zero objects detected under this condition!")
        with sc2:
            if sr["gt_available"]:
                st.metric("Source-label objects (unverified after transform)", len(sr["gt_df"]))
            else:
                st.metric("Source labels", "Unavailable")
                st.warning("No source label file was found; ground-truth comparison is unavailable.")
            if sr["gt_available"] and not sr["gt_df"].empty:
                st.dataframe(sr["gt_df"], use_container_width=True, hide_index=True)

else:
    # --- Mode: Improve Robustness Under Adverse Conditions ---
    st.success(
        "This legacy view browses image files from the existing stress-benchmark output "
        "folder. It is separate from Campaign Runner and does not curate or retrain a model."
    )

    st.header("🗄️ Legacy Failure-Visualization Gallery")
    st.caption(
        "Files in this gallery are not automatically verified failures or the persisted "
        "hard cases from the current campaign. Use Campaign Runner for campaign-specific "
        "candidate analysis and storage status."
    )

    col_h1, col_h2, col_h3, col_h4 = st.columns(4)
    failure_files = list(DRIVING_FAILURES_DIR.glob("*.png")) if DRIVING_FAILURES_DIR.exists() else []

    with col_h1:
        st.metric("Legacy image files", len(failure_files))
    with col_h2:
        st.metric("Failure verification", "Not shown here")
    with col_h3:
        st.metric("Annotation status", "Review required")
    with col_h4:
        st.metric("Campaign connection", "Separate view")

    st.divider()

    # --- Gallery of Discovered Failure Modes ---
    st.subheader("🖼️ Existing Failure-Visualization Files")
    st.caption(
        "These files are browseable examples only. Their presence does not establish "
        "that a failure was verified or queued for export."
    )

    if failure_files:
        chosen_failure = st.selectbox(
            "Select an existing visualization file",
            failure_files,
            format_func=lambda p: p.name,
        )

        f_col1, f_col2 = st.columns([3, 2])
        with f_col1:
            st.image(str(chosen_failure), caption=chosen_failure.name, use_container_width=True)
        with f_col2:
            st.markdown("#### File information")
            condition_tag = "Unknown"
            if "low light" in chosen_failure.name:
                condition_tag = "Low Light (Twilight / Shadow Attenuation)"
            elif "glare" in chosen_failure.name:
                condition_tag = "Night Headlight Glare"
            elif "fog" in chosen_failure.name:
                condition_tag = "Dense Morning Fog"

            st.write(f"**Filename condition hint:** {condition_tag}")
            st.write(f"**File name:** `{chosen_failure.name}`")
            st.write("**Verification:** Not established by this gallery")
            st.button(
                "Dataset export is not connected",
                disabled=True,
                help="This legacy gallery does not export these files or launch retraining.",
            )
    else:
        st.info("No failure visualizations found in `outputs/stress_benchmark/driving/failure_visualizations`.")

    st.divider()

    # --- Retraining status ---
    st.subheader("📋 Curation and retraining status")
    st.markdown(
        """
        This dashboard view does not approve annotations, export a training dataset,
        or start retraining. A separate, reviewed curation and evaluation process is
        required before candidate examples can be used to change model weights.
        """
    )

st.divider()
st.caption("Perceptron | Adaptive IDD-AW perception stress-testing")
