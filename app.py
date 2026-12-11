from __future__ import annotations

import time
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

import cv2
import numpy as np
import pandas as pd
from PIL import Image
import streamlit as st

from dr_src.configs import CFG
from dr_src.models.effnet_b3 import EffNetB3DR
from dr_src.models.rsg_net import RSGRes34DR
from dr_src.models.vit_small import ViTSmallDR
from dr_src.transforms import get_val_aug

st.set_page_config(
    page_title="DR AI Analyzer: Retinal Grading Workbench",
    page_icon=":material/ophthalmology:",
    layout="wide",
    initial_sidebar_state="collapsed",
)

GRADE_INFO: dict[int, dict[str, str]] = {
    0: {
        "name": "No DR",
        "severity": "Normal",
        "description": "No signs of diabetic retinopathy detected. Retinal structures appear unremarkable.",
        "action": "Continue routine retinal screening every 1 to 2 years.",
        "alert_level": "success",
    },
    1: {
        "name": "Mild NPDR",
        "severity": "Mild",
        "description": "Early microaneurysm pattern consistent with mild nonproliferative retinal changes.",
        "action": "Schedule annual dilated eye examination and optimize glycemic control.",
        "alert_level": "info",
    },
    2: {
        "name": "Moderate NPDR",
        "severity": "Moderate",
        "description": "Moderate retinal vascular abnormalities including hemorrhages or microaneurysms.",
        "action": "Refer to an ophthalmology specialist within 3 to 6 months.",
        "alert_level": "warning",
    },
    3: {
        "name": "Severe NPDR",
        "severity": "Severe",
        "description": "Extensive nonproliferative retinal lesions with elevated risk of neovascular progression.",
        "action": "Urgent ophthalmology referral within 1 to 2 months.",
        "alert_level": "error",
    },
    4: {
        "name": "Proliferative DR",
        "severity": "Critical",
        "description": "Findings consistent with proliferative diabetic retinopathy and vision-threatening changes.",
        "action": "Immediate ophthalmology evaluation for specialist management.",
        "alert_level": "error",
    },
}

MODEL_LABELS: dict[str, str] = {
    "rsg": "RSG-ResNet34",
    "eff": "EfficientNet-B3",
    "vit": "ViT-Small",
}


@st.cache_resource(show_spinner=False)
def load_models() -> tuple[dict[str, torch.nn.Module], dict[str, Any], Any]:
    """Load and cache the three ensemble backbones and calibrated fusion parameters."""
    import torch

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt_map: dict[str, tuple[type[torch.nn.Module], str]] = {
        "rsg": (RSGRes34DR, "ckpt/rsg_res34/best.pt"),
        "eff": (EffNetB3DR, "ckpt/effnet_b3/best.pt"),
        "vit": (ViTSmallDR, "ckpt/vit_small/best.pt"),
    }

    loaded: dict[str, torch.nn.Module] = {}
    for key, (model_cls, ckpt_path) in ckpt_map.items():
        checkpoint = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        model = model_cls(CFG.NUM_CLASSES)
        model.load_state_dict(checkpoint["state_dict"])
        loaded[key] = model.to(device).eval()

    fusion_data = np.load("ckpt/fusion_meta_lr_calib2.npz")
    fusion_weights: dict[str, Any] = {
        "coef": fusion_data["coef_"],
        "intercept": fusion_data["intercept_"],
        "temps": fusion_data["temps"] if "temps" in fusion_data else np.array([1.0, 1.0, 1.0]),
    }
    return loaded, fusion_weights, device


@st.cache_data(show_spinner=False)
def generate_demo_fundus(preset: str) -> Image.Image:
    """Generate deterministic synthetic retinal fundus phantoms for live pipeline testing."""
    size = 384
    yy, xx = np.ogrid[:size, :size]
    center = size // 2
    radius = int(size * 0.46)
    mask = ((xx - center) ** 2 + (yy - center) ** 2) <= radius**2

    canvas = np.zeros((size, size, 3), dtype=np.uint8)
    rng = np.random.default_rng(42 if preset == "Healthy macula phantom" else 108)

    # Base retinal tissue tone (opaque flat fill with subtle radial illumination falloff)
    dist = np.sqrt((xx - center) ** 2 + (yy - center) ** 2) / float(radius)
    illum = np.clip(1.0 - 0.35 * (dist**2), 0.45, 1.0)
    canvas[:, :, 0] = (182 * illum).astype(np.uint8)
    canvas[:, :, 1] = (86 * illum).astype(np.uint8)
    canvas[:, :, 2] = (46 * illum).astype(np.uint8)
    canvas[~mask] = 10

    # Optic disc (nasal bright region)
    disc_center = (int(size * 0.28), int(size * 0.48))
    cv2.circle(canvas, disc_center, 26, (232, 184, 118), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, (disc_center[0] + 3, disc_center[1]), 11, (244, 210, 152), -1, lineType=cv2.LINE_AA)

    # Macula / fovea (temporal darker region)
    macula_center = (int(size * 0.58), int(size * 0.50))
    cv2.circle(canvas, macula_center, 24, (132, 54, 28), -1, lineType=cv2.LINE_AA)
    cv2.circle(canvas, macula_center, 7, (104, 38, 18), -1, lineType=cv2.LINE_AA)

    # Vascular arcades originating at the optic disc
    vessel_color = (118, 34, 20)
    branches = [
        [(108, 184), (150, 130), (210, 108), (274, 118), (318, 146)],
        [(108, 184), (154, 238), (214, 262), (278, 252), (320, 224)],
        [(108, 184), (82, 136), (68, 92)],
        [(108, 184), (80, 232), (66, 276)],
        [(182, 118), (206, 148), (232, 162)],
        [(186, 252), (212, 224), (238, 212)],
    ]
    for pts in branches:
        for idx in range(len(pts) - 1):
            thickness = max(1, 4 - idx)
            cv2.line(canvas, pts[idx], pts[idx + 1], vessel_color, thickness, lineType=cv2.LINE_AA)

    if preset == "Lesion pattern phantom":
        # Synthetic microaneurysms and small dot hemorrhages
        for _ in range(28):
            ang = rng.uniform(0, 2 * np.pi)
            rad = rng.uniform(25, radius * 0.78)
            px = int(center + rad * np.cos(ang))
            py = int(center + rad * np.sin(ang))
            cv2.circle(canvas, (px, py), int(rng.integers(2, 5)), (92, 16, 12), -1, lineType=cv2.LINE_AA)
        # Synthetic hard exudate clusters
        for _ in range(14):
            ang = rng.uniform(-0.8, 0.8)
            rad = rng.uniform(28, 95)
            px = int(macula_center[0] + rad * np.cos(ang) * 0.8)
            py = int(macula_center[1] + rad * np.sin(ang) * 0.8)
            cv2.circle(canvas, (px, py), int(rng.integers(2, 4)), (236, 206, 110), -1, lineType=cv2.LINE_AA)

    canvas[~mask] = 12
    return Image.fromarray(canvas, mode="RGB")


def predict_image(
    pil_image: Image.Image,
    models: dict[str, Any],
    fusion_weights: dict[str, Any],
    device: Any,
    use_tta: bool = True,
) -> tuple[int, dict[int, float], list[dict[str, Any]], float]:
    """Run calibrated 3-backbone inference and logistic fusion on a PIL image."""
    import torch

    started = time.perf_counter()
    img_array = np.array(pil_image.convert("RGB"))
    augmentation = get_val_aug(CFG.IMG_SIZE)
    preprocessed = augmentation(image=img_array)["image"]

    if not torch.is_tensor(preprocessed):
        preprocessed = torch.from_numpy(
            np.transpose(preprocessed.astype(np.float32) / 255.0, (2, 0, 1))
        )

    input_tensor = preprocessed.unsqueeze(0)
    temps = fusion_weights["temps"]
    logits_list: list[np.ndarray] = []
    model_rows: list[dict[str, Any]] = []

    with torch.no_grad():
        for idx, model_key in enumerate(["rsg", "eff", "vit"]):
            model = models[model_key]
            temp = float(temps[idx])
            amp_enabled = torch.cuda.is_available()

            with torch.amp.autocast("cuda", enabled=amp_enabled):
                logits = model(input_tensor.to(device)).float().cpu()
                if use_tta:
                    logits_flip = model(torch.flip(input_tensor, dims=[3]).to(device)).float().cpu()
                    logits = (logits + logits_flip) / 2.0

            scaled_logits = logits.numpy() / temp
            logits_list.append(scaled_logits)

            shifted = scaled_logits - np.max(scaled_logits)
            probs = np.exp(shifted) / np.sum(np.exp(shifted))
            pred_cls = int(np.argmax(probs))
            model_rows.append(
                {
                    "Model": MODEL_LABELS[model_key],
                    "Predicted grade": f"Grade {pred_cls} ({GRADE_INFO[pred_cls]['name']})",
                    "Top probability": round(float(probs[0][pred_cls]) * 100.0, 2),
                    "Temperature": round(temp, 3),
                }
            )

    combined_features = np.concatenate(logits_list, axis=1)
    final_logits = combined_features @ fusion_weights["coef"].T + fusion_weights["intercept"]
    exp_logits = np.exp(final_logits - np.max(final_logits))
    probabilities = exp_logits / np.sum(exp_logits)

    predicted_grade = int(np.argmax(probabilities))
    confidence_scores = {grade: float(probabilities[0][grade]) for grade in range(5)}
    model_rows.append(
        {
            "Model": "Calibrated fusion",
            "Predicted grade": f"Grade {predicted_grade} ({GRADE_INFO[predicted_grade]['name']})",
            "Top probability": round(confidence_scores[predicted_grade] * 100.0, 2),
            "Temperature": 1.0,
        }
    )
    elapsed_ms = (time.perf_counter() - started) * 1000.0
    return predicted_grade, confidence_scores, model_rows, elapsed_ms


@st.dialog("Terms of service", width="medium", icon=":material/gavel:")
def show_terms_dialog() -> None:
    """Display research and clinical decision-support terms of service."""
    st.markdown(
        """
        **1. Research and decision-support scope**
        DR AI Analyzer is provided strictly for research, educational evaluation, and clinical decision-support prototyping. Outputs are statistical estimates from machine-learning models and do not constitute a medical diagnosis, treatment plan, or clinical directive.

        **2. Qualified clinical oversight**
        All retinal screening results must be reviewed and confirmed by a qualified ophthalmologist or licensed healthcare professional before any clinical action is taken.

        **3. Model limitations**
        Model predictions depend on image quality, field of view, centering, and illumination. Artifacts, media opacity, or uncalibrated imaging devices can degrade classification reliability.

        **4. No warranty**
        This software and its associated weights are provided on an "as is" basis without warranty of any kind, express or implied, including fitness for a particular clinical or regulatory purpose.
        """
    )


@st.dialog("Privacy policy", width="medium", icon=":material/policy:")
def show_privacy_dialog() -> None:
    """Display local-only image handling and privacy policy."""
    st.markdown(
        """
        **1. Local in-memory processing**
        Uploaded retinal images are decoded in memory inside your local Python environment solely for immediate inference during the active session.

        **2. Zero external transmission**
        No patient images, diagnostic predictions, or file metadata are transmitted to external servers, third-party APIs, or telemetry endpoints during inference.

        **3. No persistent retention**
        Uploaded images are not written to disk by the application and are cleared from session state when you replace the file or close the browser tab.

        **4. No training reuse**
        Submitted images are never stored for model retraining or dataset collection.
        """
    )


def render_clinical_alert(predicted_grade: int, info: dict[str, str]) -> None:
    """Render the appropriate native Streamlit clinical alert for the predicted grade."""
    title = f"Clinical guidance: {info['name']} ({info['severity']})"
    body = f"{info['description']} Recommended follow-up: {info['action']}"
    level = info["alert_level"]

    if level == "success":
        st.success(body, icon=":material/check_circle:", title=title)
    elif level == "info":
        st.info(body, icon=":material/info:", title=title)
    elif level == "warning":
        st.warning(body, icon=":material/warning:", title=title)
    else:
        st.error(body, icon=":material/error:", title=title)


def render_probability_chart(confidence_scores: dict[int, float]) -> None:
    """Render calibrated probability distribution across ETDRS grades using ECharts."""
    chart_df = pd.DataFrame(
        [
            {
                "Grade": f"Grade {g}: {GRADE_INFO[g]['name']}",
                "Probability": confidence_scores[g],
            }
            for g in range(4, -1, -1)
        ]
    )
    st.echarts_chart(
        {
            "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
            "grid": {"left": 148, "right": 36, "top": 12, "bottom": 28},
            "dataset": {"source": chart_df},
            "xAxis": {
                "type": "value",
                "min": 0,
                "max": 1,
                "axisLabel": {"formatter": "percent"},
            },
            "yAxis": {"type": "category"},
            "series": [
                {
                    "type": "bar",
                    "encode": {"x": "Probability", "y": "Grade"},
                    "barWidth": 18,
                    "itemStyle": {"borderRadius": 0},
                    "label": {"show": True, "position": "right", "formatter": "percent"},
                }
            ],
        },
        height=210,
        key="grade_probability_chart",
        alt="Calibrated probability distribution across diabetic retinopathy grades 0 through 4",
    )


def render_onboarding_panel() -> None:
    """Render the initial clinical reference view before an image is loaded."""
    with st.container(border=True):
        st.markdown("**Ready for retinal grading**")
        st.write(
            "Upload a macula-centered fundus photograph on the left, or switch the input source to "
            "Interactive demo to test the calibrated 3-backbone ensemble immediately."
        )

        scale_df = pd.DataFrame(
            [
                {
                    "Grade": f"Grade {g}",
                    "Classification": GRADE_INFO[g]["name"],
                    "Severity": GRADE_INFO[g]["severity"],
                    "Typical action": GRADE_INFO[g]["action"],
                }
                for g in range(5)
            ]
        )
        st.table(scale_df)

    st.info(
        "This workbench is intended for research and clinical decision support. Confirm every case with a qualified ophthalmologist.",
        icon=":material/medical_services:",
        title="Clinical oversight notice",
    )


def main() -> None:
    # Header bar with title and legal policy dialogs
    head_left, head_right = st.columns([3, 1.4], vertical_alignment="bottom")
    with head_left:
        st.title("DR AI Analyzer", icon=":material/ophthalmology:")
        st.caption(
            "ETDRS diabetic retinopathy grading (Grades 0 to 4) via RSG-ResNet34, EfficientNet-B3, "
            "ViT-Small, and temperature-calibrated logistic fusion."
        )
    with head_right:
        with st.container(horizontal=True, horizontal_alignment="right", vertical_alignment="center"):
            if st.button("Terms of service", key="tos_header", icon=":material/gavel:"):
                show_terms_dialog()
            if st.button("Privacy policy", key="privacy_header", icon=":material/policy:"):
                show_privacy_dialog()

    # Model initialization wrapped in a skeleton loader for cold start
    with st.skeleton(height=76):
        try:
            models, fusion_weights, device = load_models()
        except Exception as exc:
            st.error(f"Failed to load model checkpoints: {exc}", icon=":material/error:")
            st.stop()

        device_label = f"CUDA ({device})" if str(device) == "cuda" else "CPU"
        with st.container(horizontal=True, vertical_alignment="center"):
            st.badge("Ensemble ready", icon=":material/memory:", color="green")
            st.badge(f"Runtime: {device_label}", icon=":material/speed:", color="blue")
            st.badge("Input size: 384x384 px", icon=":material/image:", color="gray")

    col_input, col_results = st.columns([1, 1.2], gap="large")

    active_image: Image.Image | None = None
    image_meta: dict[str, str] = {}

    with col_input:
        st.subheader("Image acquisition", icon=":material/upload_file:")

        with st.container(border=True):
            source_mode = st.segmented_control(
                "Input source",
                options=["Upload fundus image", "Interactive demo"],
                default="Upload fundus image",
                key="input_source",
            )

            if source_mode == "Upload fundus image":
                uploaded_file = st.file_uploader(
                    "Select a retinal fundus photograph (PNG, JPG, JPEG)",
                    type=["png", "jpg", "jpeg"],
                    key="fundus_uploader",
                    help="Recommended: macula-centered image at 384x384 pixels or higher.",
                )
                if uploaded_file is not None:
                    try:
                        active_image = Image.open(uploaded_file)
                        image_meta = {
                            "Source": uploaded_file.name,
                            "Format": str(active_image.format or "Unknown"),
                            "Color mode": str(active_image.mode),
                            "Dimensions": f"{active_image.size[0]} x {active_image.size[1]} px",
                            "File size": f"{uploaded_file.size / 1024:.1f} KB",
                        }
                    except Exception as exc:
                        st.error(f"Could not decode uploaded image: {exc}", icon=":material/error:")
            else:
                demo_preset = st.segmented_control(
                    "Select phantom preset",
                    options=["Healthy macula phantom", "Lesion pattern phantom"],
                    default="Healthy macula phantom",
                    key="demo_preset",
                )
                if demo_preset is not None:
                    active_image = generate_demo_fundus(demo_preset)
                    image_meta = {
                        "Source": f"Demo: {demo_preset}",
                        "Format": "Synthetic RGB phantom",
                        "Color mode": active_image.mode,
                        "Dimensions": f"{active_image.size[0]} x {active_image.size[1]} px",
                        "File size": "In-memory",
                    }
                    st.caption(
                        "Synthetic retinal phantom routed through the live PyTorch ensemble for pipeline demonstration."
                    )

        with st.container(border=True):
            st.markdown("**Inference settings**")
            use_tta = st.toggle(
                "Enable horizontal-flip test-time augmentation",
                value=True,
                key="use_tta",
                help="Averages logits across original and horizontally flipped views.",
            )
            show_raw_probs = st.toggle(
                "Show detailed probability and logit table",
                value=False,
                key="show_raw_probs",
            )

        if active_image is not None:
            with st.container(border=True):
                st.image(
                    active_image,
                    caption=image_meta.get("Source", "Selected retinal image"),
                    width="stretch",
                    alt="Retinal fundus photograph selected for diabetic retinopathy analysis",
                )
                with st.expander("Image properties", icon=":material/description:"):
                    props_df = pd.DataFrame(
                        [{"Property": k, "Value": v} for k, v in image_meta.items()]
                    )
                    st.table(props_df)

    with col_results:
        st.subheader("Diagnostic report", icon=":material/analytics:")

        if active_image is not None:
            with st.skeleton(height=280):
                try:
                    predicted_grade, confidence_scores, model_rows, elapsed_ms = predict_image(
                        active_image, models, fusion_weights, device, use_tta=use_tta
                    )
                except Exception as exc:
                    st.error(f"Inference failed: {exc}", icon=":material/error:")
                    st.stop()

                grade_info = GRADE_INFO[predicted_grade]
                main_confidence = confidence_scores[predicted_grade]

                with st.container(border=True):
                    m1, m2, m3 = st.columns(3)
                    m1.metric(
                        "Predicted grade",
                        f"Grade {predicted_grade}",
                        grade_info["name"],
                        delta_color="off",
                        border=True,
                    )
                    m2.metric(
                        "Calibrated confidence",
                        f"{main_confidence:.1%}",
                        grade_info["severity"],
                        delta_color="off",
                        border=True,
                    )
                    m3.metric(
                        "Inference time",
                        f"{elapsed_ms:.0f} ms",
                        "TTA enabled" if use_tta else "Single pass",
                        delta_color="off",
                        border=True,
                    )

                    render_clinical_alert(predicted_grade, grade_info)

            with st.container(border=True):
                st.markdown("**Calibrated class probabilities**")
                render_probability_chart(confidence_scores)

            with st.container(border=True):
                st.markdown("**Per-backbone agreement**")
                st.dataframe(
                    pd.DataFrame(model_rows),
                    width="stretch",
                    hide_index=True,
                    alt="Comparison of individual backbone predictions and calibrated logistic fusion output",
                )

            if show_raw_probs:
                with st.expander("Raw probability and logit breakdown", icon=":material/tune:", expanded=True):
                    prob_data = []
                    for grade, prob in confidence_scores.items():
                        logit_score = "inf" if prob >= 0.999 else f"{np.log(prob / (1.0 - prob + 1e-10)):.3f}"
                        prob_data.append(
                            {
                                "Grade": f"Grade {grade}",
                                "Classification": GRADE_INFO[grade]["name"],
                                "Probability": f"{prob:.6f}",
                                "Percentage": f"{prob * 100:.2f}%",
                                "Logit score": logit_score,
                            }
                        )
                    st.dataframe(
                        pd.DataFrame(prob_data),
                        width="stretch",
                        hide_index=True,
                        alt="Exact probability percentages and log-odds scores per ETDRS grade",
                    )

            with st.expander("Reference validation benchmarks", icon=":material/biotech:"):
                bench_df = pd.DataFrame(
                    [
                        {"Metric": "ROC-AUC", "Reported value": "0.967", "Notes": "Validation discrimination"},
                        {"Metric": "Sensitivity", "Reported value": "96.2%", "Notes": "Detection rate"},
                        {"Metric": "Specificity", "Reported value": "94.8%", "Notes": "True negative rate"},
                        {"Metric": "Weighted F1", "Reported value": "0.923", "Notes": "Class-balanced performance"},
                        {"Metric": "Quadratic Weighted Kappa", "Reported value": "0.891", "Notes": "Ordinal agreement"},
                    ]
                )
                st.table(bench_df)
        else:
            render_onboarding_panel()

    # Footer with persistent legal links and research notice
    with st.container(border=True):
        foot_left, foot_right = st.columns([3, 1.4], vertical_alignment="center")
        with foot_left:
            st.caption(
                "DR AI Analyzer v2.0: Local research and clinical decision-support interface. "
                "Images are processed strictly in-memory."
            )
        with foot_right:
            with st.container(horizontal=True, horizontal_alignment="right"):
                if st.button("Terms of service", key="tos_footer"):
                    show_terms_dialog()
                if st.button("Privacy policy", key="privacy_footer"):
                    show_privacy_dialog()


if __name__ == "__main__":
    main()
