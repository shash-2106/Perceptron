"""Perception lab: set physical state and observation conditions independently, render, and test the model."""
from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import streamlit as st

from src.physical_state.core.schemas import (
    DEFECT_TYPES,
    ObservationCondition,
    ObservationState,
    PhysicalState,
    Progression,
    ScenarioSpec,
    Split,
    TemporalProfile,
)
from src.physical_state.core.seeding import derive_seed, make_rng
from src.physical_state.dashboard.common import (
    DECISION_ICON,
    env_label,
    get_ctx,
    get_simulators,
    image_row,
    line_chart,
    model_options,
    overlay,
    pct,
    predictor_for,
    production_version,
    render_spec,
    sample_rows,
    ground_truth_frame,
)
from src.physical_state.evaluation.failure_analyzer import analyze_sample
from src.physical_state.simulation.rendering import line_mask, to_uint8
from src.physical_state.training.dataset import encode_context

# Conditions applied purely in image space (usable on an uploaded photo).
IMAGE_SPACE = {
    "surface": ["illumination_intensity", "illumination_direction", "surface_speed", "reflections", "exposure",
                "sensor_noise"],
    "rotating": ["viewpoint", "illumination", "vibration", "occlusion"],
    "outdoor": ["rain", "fog", "shadows", "illumination", "viewpoint", "atmospheric_noise"],
}


def condition_inputs(environment: str, names: list[str], key: str) -> list[ObservationCondition]:
    conditions = []
    length = get_ctx().config.environment(environment).sequence_length
    for name in names:
        c1, c2, c3 = st.columns([2, 2, 1])
        severity = c1.slider(f"{name} severity", 0.0, 1.0, 0.6, 0.05, key=f"{key}-{name}-sev")
        profile = c2.selectbox(f"{name} temporal profile", [p.value for p in TemporalProfile], key=f"{key}-{name}-prof",
                               help="constant: whole sequence · transient: brief · ramp: growing · flicker: on/off")
        start = c3.number_input("start frame", 0, length - 1, 0 if profile != "transient" else length // 2,
                                key=f"{key}-{name}-start")
        conditions.append(ObservationCondition(
            name=name, severity=severity, profile=TemporalProfile(profile), start_frame=int(start),
            duration=2 if profile == "transient" else None))
    return conditions


def show_prediction(arrays_like: dict, truth: dict | None, version: str, mc: int) -> None:
    predictor = predictor_for(version, mc)
    batch = predictor.predict(arrays_like["frames"][None], arrays_like["reference"][None], arrays_like["context"][None])
    row = batch.row(0)
    st.subheader(f"Model prediction · `{version}`")
    c = st.columns(4)
    c[0].metric("Decision", DECISION_ICON[row["decision"]])
    c[1].metric("P(physical state changed)", pct(row["change_probability"]),
                help=f"Calibrated (temperature {predictor.temperature}), mean of {mc} MC-dropout passes")
    c[2].metric("Predictive entropy", f"{row['entropy']:.3f}",
                help=f"Escalation threshold {predictor.uncertainty_threshold:.3f}")
    c[3].metric("Mutual information (epistemic)", f"{row['mutual_information']:.3f}")
    c = st.columns(3)
    c[0].metric("Predicted defect type", row["predicted_type"])
    c[1].metric("Predicted severity", f"{row['predicted_severity']:.2f}")
    c[2].metric("MC spread of P(change)", f"±{row['change_std']:.3f}")

    if row["decision"] == "ambiguous":
        st.warning(f"**Not reliable → escalated.** The predictive entropy {row['entropy']:.2f} exceeds the tuned "
                   f"threshold {predictor.uncertainty_threshold:.2f}, so the system makes no physical-state claim and "
                   "routes the case for review.")
    elif row["mutual_information"] > 0.1:
        st.info("**Use with caution.** The decision is confident overall, but the MC-dropout passes disagree "
                "(high mutual information), which indicates an unfamiliar input.")
    else:
        st.success(f"**Considered reliable.** Entropy {row['entropy']:.2f} is below the threshold "
                   f"{predictor.uncertainty_threshold:.2f} and the MC passes agree.")

    c1, c2 = st.columns([3, 2])
    with c1:
        frames = pd.DataFrame({"frame": range(len(row["frame_probabilities"])),
                               "P(changed by this frame)": row["frame_probabilities"]})
        if truth is not None:
            frames["ground truth: defect present"] = [float(x) for x in truth["frame_present"]]
        melted = frames.melt("frame", var_name="series", value_name="value")
        line_chart(melted, "frame", "value", color="series", title="Per-frame estimate (temporal reasoning)")
    with c2:
        probs = pd.DataFrame({"type": list(row["type_probabilities"]), "p": list(row["type_probabilities"].values())})
        st.bar_chart(probs, x="type", y="p", height=230)
    heat = batch.mask_probabilities[0]
    st.caption("Predicted defect location (final frame, red) vs simulator ground truth (blue)")
    final = arrays_like["frames"][-1]
    predicted = overlay(final, heat, colour=(255, 30, 30))
    images, captions = [final, predicted], ["final frame", "predicted location"]
    if truth is not None:
        images.append(overlay(final, truth["mask"], colour=(30, 90, 255)))
        captions.append("ground-truth location")
    image_row(images, captions, 180)

    if truth is not None:
        categories = analyze_sample(
            changed=truth["changed"], observable=truth["observable"], defect=truth["defect"],
            severity=truth["severity"], onset=max(truth["onset"], 0), decision=row["decision"],
            change_probability=row["change_probability"],
            predicted_type=int(np.argmax(batch.type_probabilities[0, 1:]) + 1),
            predicted_severity=row["predicted_severity"], frame_probabilities=batch.frame_probabilities[0],
            change_threshold=predictor.change_threshold)
        if categories:
            st.error("Compared with simulator ground truth, this is a failure: " +
                     ", ".join(c.value.replace("_", " ") for c in categories))
        else:
            st.success("Compared with simulator ground truth: no failure.")


def simulator_mode(version: str, mc: int) -> None:
    config = get_ctx().config
    left, right = st.columns(2)
    with left:
        st.subheader("Physical state (ground truth)")
        environment = st.selectbox("Environment", config.enabled_environments, format_func=env_label)
        env = config.environment(environment)
        defect = st.selectbox("Physical change", ["none", *[d.value for d in env.defect_types]], index=1)
        severity = st.slider("Defect severity", 0.05, 1.0, 0.6, 0.05, disabled=defect == "none")
        progression = st.radio("Progression", ["gradual", "sudden"], horizontal=True, disabled=defect == "none")
        onset = st.slider("Onset frame", 0, env.sequence_length - 1, 2, disabled=defect == "none")
        geometry_seed = st.number_input("Defect geometry seed", 0, 10_000, 3)
    with right:
        st.subheader("Observation conditions (independent of the state)")
        names = st.multiselect("Conditions", list(env.observation_conditions), default=[])
        conditions = condition_inputs(environment, names, "lab")
        seed = st.number_input("Scene / noise seed", 0, 1_000_000, 7)
    if defect == "none":
        physical = PhysicalState()
    else:
        location = tuple(np.round(make_rng(derive_seed(geometry_seed, "loc")).uniform(0.25, 0.75, 2), 3))
        physical = PhysicalState(defect_type=defect, severity=severity, progression=Progression(progression),
                                 onset_frame=onset, ramp_frames=3 if progression == "gradual" else 1,
                                 location=location, orientation=float(geometry_seed % 31) / 10, shape_seed=int(geometry_seed))
    spec = ScenarioSpec(environment=environment, physical_state=physical,
                        observation=ObservationState(conditions=tuple(conditions)), sequence_length=env.sequence_length,
                        image_size=env.image_size, seed=int(seed), split=Split.LOOP,
                        generator_version=config.settings.generator_version)
    sample = render_spec(spec)
    st.header("Rendered observation")
    sample_rows(sample)
    gt = sample.ground_truth
    st.subheader("Simulator ground truth")
    c = st.columns(5)
    c[0].metric("State changed", "yes" if gt.state_changed else "no")
    c[1].metric("Defect type", gt.defect_type.value)
    c[2].metric("Final severity", f"{gt.final_severity:.2f}")
    c[3].metric("Observable", "yes" if gt.observable else "no")
    c[4].metric("Expected decision", gt.expected_decision.value)
    with st.expander("Per-frame ground truth (visibility, observability, condition intensity)"):
        st.dataframe(ground_truth_frame(sample), hide_index=True, width="stretch")
    st.caption(f"sample_id `{spec.sample_id()}` · content SHA-256 `{sample.content_sha256[:16]}…` · "
               f"geometry modified: {sample.geometry_modified}")
    arrays_like = {"frames": sample.frames, "reference": sample.reference,
                   "context": encode_context(sample.context, environment, config)}
    mask_size = config.model.heads.mask_size
    truth = {"changed": gt.state_changed, "observable": gt.observable,
             "defect": [d.value for d in DEFECT_TYPES].index(gt.defect_type.value), "severity": gt.final_severity,
             "onset": gt.onset_frame if gt.onset_frame is not None else -1,
             "frame_present": [f.defect_present for f in gt.frames],
             "mask": cv2.resize(sample.masks[-1], (mask_size, mask_size), interpolation=cv2.INTER_AREA)}
    show_prediction(arrays_like, truth, version, mc)


def upload_mode(version: str, mc: int) -> None:
    config = get_ctx().config
    st.info("Uploaded images are outside the simulator's training distribution. The upload is used as the healthy "
            "reference; observation conditions are applied to it. Ground truth is known **by construction**: the "
            "state is unchanged unless you inject a synthetic crack, so any 'changed' prediction on an untouched "
            "upload is a false alarm. Watch whether uncertainty rises on this unfamiliar input.")
    file = st.file_uploader("Image", type=["png", "jpg", "jpeg", "bmp"])
    if file is None:
        return
    environment = st.selectbox("Observation-condition set and context", config.enabled_environments,
                               format_func=env_label, key="up-env")
    env = config.environment(environment)
    image = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        st.error("Could not decode the image")
        return
    image = cv2.resize(cv2.cvtColor(image, cv2.COLOR_BGR2RGB), (env.image_size, env.image_size),
                       interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    names = st.multiselect("Conditions", IMAGE_SPACE[environment], key="up-cond")
    conditions = condition_inputs(environment, names, "up")
    inject = st.checkbox("Inject a synthetic crack (a genuine physical change)")
    onset = st.slider("Crack onset frame", 0, env.sequence_length - 1, 3, disabled=not inject)
    spec = ScenarioSpec(environment=environment, physical_state=PhysicalState(),
                        observation=ObservationState(conditions=tuple(conditions)), sequence_length=env.sequence_length,
                        image_size=env.image_size, seed=11, split=Split.LOOP,
                        generator_version=config.settings.generator_version)
    simulator = get_simulators()[environment]
    plan = simulator.make_plan(spec)
    size = env.image_size
    crack = line_mask(size, np.array([[0.3, 0.25], [0.42, 0.45], [0.38, 0.6], [0.55, 0.78]]) * size, thickness=1.2)
    frames, masks, contexts = [], [], []
    for t in range(env.sequence_length):
        base = image * (1 - 0.6 * crack)[..., None] if inject and t >= onset else image
        mask = crack if inject and t >= onset else np.zeros((size, size), np.float32)
        observed, mask_obs, occlusion = simulator.apply_conditions(base, mask, plan, t,
                                                                   make_rng(derive_seed(11, "frame", t)))
        noisy = simulator._add_noise(observed, simulator.sensor_sigma(plan, t), make_rng(derive_seed(11, "noise", t)))
        frames.append(to_uint8(noisy))
        masks.append(mask_obs * (1 - occlusion))
        contexts.append(simulator.context_at(plan, t, make_rng(derive_seed(11, "context", t))))
    frames_arr = np.stack(frames)
    reference = to_uint8(image)
    image_row([reference, *frames], ["reference (upload)", *[f"t={t}" for t in range(len(frames))]], 110)
    mask_size = config.model.heads.mask_size
    truth = {"changed": inject, "observable": True, "defect": 1 if inject else 0, "severity": 0.6 if inject else 0.0,
             "onset": onset if inject else -1, "frame_present": [inject and t >= onset for t in range(len(frames))],
             "mask": cv2.resize(masks[-1], (mask_size, mask_size), interpolation=cv2.INTER_AREA)}
    show_prediction({"frames": frames_arr, "reference": reference,
                     "context": encode_context(contexts, environment, config)}, truth, version, mc)


def render() -> None:
    st.title("Perception lab")
    st.write("Change the **physical state** and the **observation conditions** independently and see whether the "
             "model separates them. Simulator ground truth and model prediction are shown separately.")
    versions = model_options()
    if not versions:
        st.warning("Train a model first (Setup page).")
        return
    c1, c2, c3 = st.columns([2, 1, 2])
    default = production_version()
    version = c1.selectbox("Model", versions, index=versions.index(default) if default in versions else 0)
    mc = c2.number_input("MC-dropout passes", 1, 50, get_ctx().config.inference.mc_dropout_samples)
    mode = c3.radio("Input", ["Simulator sample", "Upload an image"], horizontal=True)
    if mode == "Simulator sample":
        simulator_mode(version, int(mc))
    else:
        upload_mode(version, int(mc))
