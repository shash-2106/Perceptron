
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
import plotly.express as px
from ultralytics import YOLO


# --------------------------------------------------
# 1. PROJECT PATHS
# --------------------------------------------------

ROOT = Path(__file__).resolve().parents[2]

CHECKPOINT = (
    ROOT / "iddaw_yolov8m_baseline" / "weights" / "best.pt"
)

DATASET = ROOT / "data" / "processed" / "idd_aw"

IMAGE_DIR = DATASET / "images" / "val"
LABEL_DIR = DATASET / "labels" / "val"

RESULTS_CSV = (
    ROOT / "iddaw_yolov8m_baseline" / "results.csv"
)

CLASS_NAMES = {
    0: "car",
    1: "motorcycle",
    2: "rider",
    3: "person",
    4: "bus",
    5: "truck",
    6: "auto_rickshaw",
}


# --------------------------------------------------
# 2. PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Perceptron | Agentic Perception",
    page_icon="🚗",
    layout="wide",
)

st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }

    div[data-testid="stMetric"] {
        background-color: rgba(128,128,128,0.08);
        padding: 15px;
        border-radius: 10px;
    }

    </style>
    """,
    unsafe_allow_html=True,
)


# --------------------------------------------------
# 3. MODEL LOADING
# --------------------------------------------------

@st.cache_resource
def load_model(checkpoint_path):
    return YOLO(checkpoint_path)


# --------------------------------------------------
# 4. DATASET UTILITIES
# --------------------------------------------------

def get_validation_images():

    if not IMAGE_DIR.exists():
        return []

    extensions = ["*.jpg", "*.jpeg", "*.png"]

    images = []

    for ext in extensions:
        images.extend(IMAGE_DIR.glob(ext))

    return sorted(images)


def get_ground_truth(image_path):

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

                x_center, y_center, box_width, box_height = (
                    map(float, values[1:])
                )

                x1 = int((x_center - box_width / 2) * width)
                y1 = int((y_center - box_height / 2) * height)

                x2 = int((x_center + box_width / 2) * width)
                y2 = int((y_center + box_height / 2) * height)

                detections.append({
                    "Class": CLASS_NAMES.get(
                        class_id, str(class_id)
                    ),
                    "x1": x1,
                    "y1": y1,
                    "x2": x2,
                    "y2": y2,
                })

                cv2.rectangle(
                    image,
                    (x1, y1),
                    (x2, y2),
                    (0, 255, 0),
                    2,
                )

                cv2.putText(
                    image,
                    CLASS_NAMES.get(class_id, str(class_id)),
                    (x1, max(y1 - 5, 15)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 255, 0),
                    2,
                )

    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    return image, pd.DataFrame(detections)


# --------------------------------------------------
# 5. HEADER
# --------------------------------------------------

st.title("🚗 PERCEPTRON")

st.subheader("Closed-Loop Agentic Perception Stress-Testing")

st.caption(
    "An adaptive framework for evaluating perception robustness "
    "under adverse driving conditions."
)

st.divider()


# --------------------------------------------------
# 6. SIDEBAR
# --------------------------------------------------

st.sidebar.title("Campaign Configuration")

domain = st.sidebar.selectbox(
    "Testing Domain",
    ["Driving"],
)

objective = st.sidebar.selectbox(
    "Testing Objective",
    [
        "Improve robustness under adverse conditions",
        "Evaluate perception failures",
    ],
)

max_iterations = st.sidebar.number_input(
    "Maximum Iterations",
    min_value=1,
    max_value=100,
    value=10,
)

confidence = st.sidebar.slider(
    "Detection Confidence Threshold",
    min_value=0.05,
    max_value=0.95,
    value=0.25,
    step=0.05,
)

st.sidebar.divider()

st.sidebar.markdown("**Current Model**")
st.sidebar.write("YOLOv8m")
st.sidebar.write("Dataset: IDD-AW")
st.sidebar.write("Inference: CPU")


# --------------------------------------------------
# 7. MODEL AND DATASET STATUS
# --------------------------------------------------

model_exists = CHECKPOINT.exists()
dataset_exists = IMAGE_DIR.exists()

col1, col2, col3 = st.columns(3)

with col1:
    st.metric(
        "Model Checkpoint",
        "Available" if model_exists else "Missing",
    )

with col2:
    st.metric(
        "Validation Dataset",
        "Available" if dataset_exists else "Missing",
    )

with col3:

    image_count = len(get_validation_images())

    st.metric(
        "Validation Images",
        image_count,
    )


if not model_exists:

    st.error(
        f"Checkpoint not found: {CHECKPOINT}"
    )

    st.stop()


if not dataset_exists:

    st.error(
        f"Validation image directory not found: {IMAGE_DIR}"
    )

    st.stop()


# --------------------------------------------------
# 8. TRAINING METRICS
# --------------------------------------------------

st.header("Baseline Model Performance")

if RESULTS_CSV.exists():

    metrics = pd.read_csv(RESULTS_CSV)

    metrics.columns = [
        column.strip() for column in metrics.columns
    ]

    latest = metrics.iloc[-1]

    metric_mapping = {
        "Precision": "metrics/precision(B)",
        "Recall": "metrics/recall(B)",
        "mAP50": "metrics/mAP50(B)",
        "mAP50-95": "metrics/mAP50-95(B)",
    }

    metric_cols = st.columns(4)

    for col, (label, column) in zip(
        metric_cols, metric_mapping.items()
    ):

        if column in metrics.columns:

            value = float(latest[column])

            col.metric(
                label,
                f"{value:.4f}",
            )

    st.markdown("#### Training Progress")

    chart_columns = [
        column for column in [
            "metrics/precision(B)",
            "metrics/recall(B)",
            "metrics/mAP50(B)",
            "metrics/mAP50-95(B)",
        ]
        if column in metrics.columns
    ]

    if chart_columns:

        chart_data = metrics[chart_columns].copy()

        chart_data["Epoch"] = range(1, len(chart_data) + 1)

        chart_data = chart_data.melt(
            id_vars="Epoch",
            var_name="Metric",
            value_name="Value",
        )

        fig = px.line(
            chart_data,
            x="Epoch",
            y="Value",
            color="Metric",
            markers=True,
            title="Model Performance Across Epochs",
        )

        st.plotly_chart(fig, use_container_width=True)

else:

    st.warning(
        "results.csv not found. Training metrics are unavailable."
    )


st.divider()


# --------------------------------------------------
# 9. PERCEPTION LAB
# --------------------------------------------------

st.header("Perception Lab")

st.write(
    "Run the trained detector on real IDD-AW validation images."
)

images = get_validation_images()

if not images:

    st.warning("No validation images were found.")

    st.stop()


selected_image = st.selectbox(
    "Select a validation image",
    images,
    format_func=lambda path: path.name,
)

run_inference = st.button(
    "Run Perception",
    type="primary",
    use_container_width=True,
)


if run_inference:

    with st.spinner("Loading model and running inference..."):

        model = load_model(str(CHECKPOINT))

        results = model.predict(
            source=str(selected_image),
            conf=confidence,
            imgsz=640,
            device="cpu",
            verbose=False,
        )

        result = results[0]

        original = cv2.imread(str(selected_image))

        original = cv2.cvtColor(
            original, cv2.COLOR_BGR2RGB
        )

        predicted = result.plot()

        predicted = cv2.cvtColor(
            predicted, cv2.COLOR_BGR2RGB
        )

        ground_truth, gt_table = get_ground_truth(
            selected_image
        )

        boxes = result.boxes

        prediction_rows = []

        for box in boxes:

            class_id = int(box.cls[0].item())

            prediction_rows.append({

                "Class": result.names[class_id],

                "Confidence": round(
                    float(box.conf[0].item()), 4
                ),

                "x1": round(float(box.xyxy[0][0].item()), 1),

                "y1": round(float(box.xyxy[0][1].item()), 1),

                "x2": round(float(box.xyxy[0][2].item()), 1),

                "y2": round(float(box.xyxy[0][3].item()), 1),

            })

        prediction_table = pd.DataFrame(
            prediction_rows
        )

        st.session_state["perception_result"] = {
            "original": original,
            "predicted": predicted,
            "ground_truth": ground_truth,
            "predictions": prediction_table,
            "gt_table": gt_table,
            "image_name": selected_image.name,
        }


# --------------------------------------------------
# 10. DISPLAY RESULTS
# --------------------------------------------------

if "perception_result" in st.session_state:

    output = st.session_state["perception_result"]

    st.subheader(
        f"Results: {output['image_name']}"
    )

    image_col1, image_col2, image_col3 = st.columns(3)

    with image_col1:

        st.markdown("**Original Image**")

        st.image(
            output["original"],
            use_container_width=True,
        )

    with image_col2:

        st.markdown("**YOLO Predictions**")

        st.image(
            output["predicted"],
            use_container_width=True,
        )

    with image_col3:

        st.markdown("**Ground Truth**")

        st.image(
            output["ground_truth"],
            use_container_width=True,
        )

    st.divider()

    prediction_table = output["predictions"]

    ground_truth_table = output["gt_table"]

    result_col1, result_col2 = st.columns(2)

    with result_col1:

        st.subheader("Prediction Summary")

        st.metric(
            "Total Predictions",
            len(prediction_table),
        )

        if not prediction_table.empty:

            st.dataframe(
                prediction_table,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.info("No objects detected.")

    with result_col2:

        st.subheader("Ground Truth Summary")

        st.metric(
            "Annotated Objects",
            len(ground_truth_table),
        )

        if not ground_truth_table.empty:

            st.dataframe(
                ground_truth_table,
                use_container_width=True,
                hide_index=True,
            )

        else:

            st.warning(
                "No ground-truth annotations found for this image."
            )


st.divider()

st.caption(
    "Perceptron | Phase 2 Dashboard Prototype | "
    "Metrics and predictions are displayed from local project artifacts."
)
