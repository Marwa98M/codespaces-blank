import os
from pathlib import Path
import time
import kagglehub
import numpy as np
from PIL import Image
import streamlit as st
import torch
from model import UNetEfficientNetLesionSegmenter, MaskGuidedDRClassifier
from preprocess import preprocess_two_images

STAGE01_MODEL_HANDLE = "marwam98/best-unet-model/other/default"
STAGE02_MODEL_HANDLE = "marwam98/best-stage02-ddr-classifier/other/default"
PREPROCESS_SIZE = (512, 512)
DISPLAY_SIZE = (260, 260)  # Specific (width, height) for displayed web app images
device = "cpu"

LESION_LABELS = {
    0: "MA (Microaneurysms)",
    1: "HE (Haemorrhages)",
    2: "EX (Hard Exudates)",
    3: "SE (Soft Exudates)",
}

DR_LABELS = {
    0: "no-dr",
    1: "mild",
    2: "moderate",
    3: "severe",
    4: "pdr",
}


def apply_clinical_theme():
  st.set_page_config(
      page_title="RetinaGuard DR — Two-Stage Diabetic Retinopathy Screening",
      page_icon="🩺",
      layout="wide",
      initial_sidebar_state="expanded",
  )
  st.markdown(
      """
      <style>
      .stApp {
          background: radial-gradient(circle at top left, #f4f9fc 0%, #eef4f8 55%, #e8f0f6 100%);
      }
      .hero-card {
          background: linear-gradient(125deg, #0b3954 0%, #087e8b 100%);
          color: #ffffff;
          padding: 1.35rem 1.75rem;
          border-radius: 16px;
          box-shadow: 0 10px 25px rgba(11, 57, 84, 0.14);
          margin-bottom: 1.2rem;
      }
      .hero-card h1 {
          color: #ffffff !important;
          font-size: 1.8rem !important;
          margin: 0 0 0.3rem 0 !important;
      }
      .hero-card p {
          color: #dff3f6 !important;
          margin: 0 !important;
          font-size: 0.96rem;
      }
      .result-banner {
          background: #ffffff;
          border-left: 6px solid #087e8b;
          border-radius: 12px;
          padding: 1rem 1.25rem;
          box-shadow: 0 4px 14px rgba(15, 23, 42, 0.06);
          margin: 0.75rem 0;
      }
      div.stButton > button[kind="primary"] {
          background: linear-gradient(90deg, #0b3954 0%, #087e8b 100%);
          color: #ffffff;
          border: none;
          border-radius: 10px;
          padding: 0.6rem 1.25rem;
          font-weight: 600;
          box-shadow: 0 4px 12px rgba(8, 126, 139, 0.25);
      }
      div.stButton > button[kind="primary"]:hover {
          filter: brightness(1.06);
      }
      </style>
      """,
      unsafe_allow_html=True,
  )


def resize_for_display(
    img: Image.Image | np.ndarray, size: tuple[int, int] = DISPLAY_SIZE
) -> Image.Image:
  """Resizes an image to an exact (width, height) for clean web app display."""
  if isinstance(img, np.ndarray):
    pil_img = Image.fromarray(img).convert("RGB")
  else:
    pil_img = img.convert("RGB")
  return pil_img.resize(size, Image.Resampling.LANCZOS)


def iter_valid_images(images: list[Image.Image | None]):
  """Yields (1-based slot index, PIL.Image) for non-None images in order."""
  for slot_idx, img in enumerate(images, start=1):
    if img is not None:
      yield slot_idx, img


def load_raw_retina_uploads():
  """Loads left and right raw retinal images and clears stale state if uploads change."""
  st.markdown("### 1. Retinal Fundus Upload (Left & Right Eye)")
  col1, col2 = st.columns(2, gap="large")
  with col1:
    with st.container(border=True):
      file_1 = st.file_uploader(
          "Choose your left retinal image",
          type=["png", "jpg", "jpeg", "webp"],
          key="photo_left",
      )
  with col2:
    with st.container(border=True):
      file_2 = st.file_uploader(
          "Choose your right retinal image",
          type=["png", "jpg", "jpeg", "webp"],
          key="photo_right",
      )

  upload_signature = (
      (file_1.name, file_1.size) if file_1 is not None else None,
      (file_2.name, file_2.size) if file_2 is not None else None,
  )
  if st.session_state.get("upload_signature") != upload_signature:
    st.session_state["upload_signature"] = upload_signature
    st.session_state["preprocessed_images"] = [None, None]
    st.session_state["stage02_preds"] = {}
    st.session_state["show_gradcam"] = False

  raw_1 = Image.open(file_1).convert("RGB") if file_1 is not None else None
  raw_2 = Image.open(file_2).convert("RGB") if file_2 is not None else None

  eye_names = {1: "Left Retinal Image", 2: "Right Retinal Image"}
  if raw_1 is not None or raw_2 is not None:
    out_1, out_2 = st.columns(2, gap="large")
    with out_1:
      if raw_1 is not None:
        st.image(
            resize_for_display(raw_1, DISPLAY_SIZE),
            caption=f"{eye_names[1]} ({file_1.name})",
            width=DISPLAY_SIZE[0],
        )
    with out_2:
      if raw_2 is not None:
        st.image(
            resize_for_display(raw_2, DISPLAY_SIZE),
            caption=f"{eye_names[2]} ({file_2.name})",
            width=DISPLAY_SIZE[0],
        )

  return [raw_1, raw_2]


def run_preprocess_and_display(raw_images: list[Image.Image | None]):
  """Preprocesses uploaded left/right images using preprocess_two_images and stores them."""
  raw_1, raw_2 = raw_images[0], raw_images[1]
  if raw_1 is None and raw_2 is None:
    st.warning(
        "Upload your left and/or right retinal image before clicking Preprocess and Classify."
    )
    return None

  with st.spinner("Standardizing retinal scans and running pipeline..."):
    prep_1, prep_2 = preprocess_two_images(
        raw_1,
        raw_2,
        target_size=PREPROCESS_SIZE,
        return_type="pil",
    )

  st.session_state["preprocessed_images"] = [prep_1, prep_2]
  st.session_state["stage02_preds"] = {}
  st.session_state["show_gradcam"] = False
  return [prep_1, prep_2]


def display_preprocessed_images(prep_images: list[Image.Image | None]):
  """Displays preprocessed left/right images resized to DISPLAY_SIZE without size/mode text."""
  if not prep_images or all(img is None for img in prep_images):
    return

  st.markdown("### 2. Standardized Retinal Images")
  c1, c2 = st.columns(2, gap="large")
  with c1:
    if prep_images[0] is not None:
      st.image(
          resize_for_display(prep_images[0], DISPLAY_SIZE),
          caption="Preprocessed Left Retinal Image",
          width=DISPLAY_SIZE[0],
      )
  with c2:
    if prep_images[1] is not None:
      st.image(
          resize_for_display(prep_images[1], DISPLAY_SIZE),
          caption="Preprocessed Right Retinal Image",
          width=DISPLAY_SIZE[0],
      )


def to_batch_tensor(images: list[Image.Image | None]) -> torch.Tensor | None:
  valid_imgs = [img for _, img in iter_valid_images(images)]
  if not valid_imgs:
    return None
  arrays = [np.asarray(img, dtype=np.float32) / 255.0 for img in valid_imgs]
  return torch.from_numpy(np.stack(arrays, axis=0)).permute(0, 3, 1, 2)


@st.cache_resource(show_spinner="Downloading model from Kaggle...")
def download_model_dir(handle: str) -> Path:
  return Path(kagglehub.model_download(handle))


@st.cache_resource(show_spinner="Loading Stage 01 segmentation model...")
def load_pytorch_model(weights_path: str):
  model = UNetEfficientNetLesionSegmenter(
      in_channels=3, classes=4, dropout=0.2
  ).to("cpu")
  state_dict = torch.load(weights_path, map_location="cpu")
  if isinstance(state_dict, dict) and "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]
  model.load_state_dict(state_dict)
  model.to("cpu")
  model.eval()
  return model


def model_prediction(model, images: list[Image.Image | None]):
  """Stage 01 segmentation output is commented out."""
  # valid_pairs = list(iter_valid_images(images))
  # if not valid_pairs:
  #   return
  #
  # batch = to_batch_tensor(images)
  # thresh_tensor = torch.tensor(
  #     [0.60, 0.70, 0.70, 0.25], dtype=torch.float32
  # ).view(1, -1, 1, 1)
  #
  # with torch.no_grad():
  #   logits = model(batch)
  #   probs = torch.sigmoid(logits)
  #   preds = (probs > thresh_tensor).bool()  # shape: (N, 4, H, W)
  #
  # st.subheader("Stage 01 Detected Lesions")
  # for batch_idx, (slot_idx, _) in enumerate(valid_pairs):
  #   detected = [
  #       LESION_LABELS[ch]
  #       for ch in range(preds.shape[1])
  #       if preds[batch_idx, ch].any().item()
  #   ]
  #   if detected:
  #     st.write(f"**Image {slot_idx}:** " + ", ".join(detected))
  #   else:
  #     st.write(f"**Image {slot_idx}:** No lesions detected above threshold")
  return None


@st.cache_resource(show_spinner="Loading Stage 02 DDR classifier...")
def load_stage02_model(
    weights_path: str,
    stage1_weights_path: str | None = None,
    device: str = "cpu",
):
  dr_classifier = MaskGuidedDRClassifier(
      backbone_name="efficientnet_b0",
      stage1_checkpoint_path=stage1_weights_path,
      num_classes=6,
      pretrained=False,
      device=device,
  ).to(device)
  state_dict = torch.load(weights_path, map_location=device)
  if isinstance(state_dict, dict) and "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]
  dr_classifier.load_state_dict(state_dict)
  dr_classifier.eval()
  return dr_classifier


def run_stage02_prediction(dr_classifier, images: list[Image.Image | None]):
  """Runs Stage 02 classification (classes 0-4) and displays inference prediction time."""
  valid_pairs = list(iter_valid_images(images))
  if not valid_pairs:
    return {}

  batch = to_batch_tensor(images)
  t_start = time.perf_counter()
  with torch.no_grad():
    logits = dr_classifier(batch)
    logits_0_4 = logits[:, :5]
    probs_0_4 = torch.softmax(logits_0_4, dim=-1)
    pred_classes = torch.argmax(probs_0_4, dim=-1)
  elapsed_ms = (time.perf_counter() - t_start) * 1000.0
  per_img_ms = elapsed_ms / max(len(valid_pairs), 1)

  pred_list = pred_classes.tolist()
  eye_names = {1: "Left Retinal Image", 2: "Right Retinal Image"}
  preds_by_slot: dict[int, int] = {}

  st.markdown("### 3. Stage 02 Severity Grading")
  m1, m2 = st.columns(2)
  m1.metric("Inference Prediction Time (Batch)", f"{elapsed_ms:.1f} ms")
  m2.metric("Avg. Prediction Time / Image", f"{per_img_ms:.1f} ms")

  cols = st.columns(len(valid_pairs), gap="large")
  for col, (batch_idx, (slot_idx, _)) in enumerate(
      zip(range(len(valid_pairs)), valid_pairs)
  ):
    cls_idx = int(pred_list[batch_idx])
    preds_by_slot[slot_idx] = cls_idx
    p_vec = probs_0_4[batch_idx]
    label = DR_LABELS.get(cls_idx, f"unknown ({cls_idx})")
    eye_title = eye_names.get(slot_idx, f"Image {slot_idx}")

    with cols[col]:
      with st.container(border=True):
        st.markdown(f"**{eye_title}**")
        st.markdown(f"Predicted Stage: `{cls_idx}` — **{label.upper()}**")
        st.caption(f"Inference time: {per_img_ms:.1f} ms")
        st.caption(
            "Probabilities (0–4): "
            + " · ".join(
                f"{DR_LABELS[i]}: {p_vec[i].item():.2f}"
                for i in range(len(DR_LABELS))
            )
        )

  final_cls_idx = max(pred_list)
  final_label = DR_LABELS.get(final_cls_idx, f"unknown ({final_cls_idx})")
  st.markdown(
      f"""
      <div class="result-banner">
          <strong>Final Result (Max Across Uploaded Images):</strong>
          <code>{final_cls_idx}</code> — <strong>{final_label.upper()}</strong>
          <span style="float:right; color:#475569; font-size:0.9rem;">
              Inference Prediction Time: <strong>{elapsed_ms:.1f} ms</strong>
          </span>
      </div>
      """,
      unsafe_allow_html=True,
  )
  st.session_state["stage02_preds"] = preds_by_slot
  return preds_by_slot


def render_gradcam_explanation(
    dr_classifier,
    retina_output,
    preprocess_fn,
    device,
    class_names=None,
    stage02_preds: dict[int, int] | None = None,
):
  """Renders Grad-CAM overlays using the Stage 02 chosen class when Explain is clicked."""
  eye_names = {1: "Left Retinal Image", 2: "Right Retinal Image"}
  items = [
      (slot_idx, eye_names.get(slot_idx, f"Image {slot_idx}"), img)
      for slot_idx, img in iter_valid_images(retina_output)
  ]
  if not items:
    st.info("Preprocess retinal image(s) first to enable Grad-CAM explanation.")
    return

  st.markdown("### 4. Visual Explainability (Grad-CAM)")
  st.session_state.setdefault("show_gradcam", False)

  if st.button("Explain", key="btn_explain_gradcam"):
    st.session_state.show_gradcam = True

  if not st.session_state.show_gradcam:
    return

  preds_map = stage02_preds or st.session_state.get("stage02_preds", {})
  cols = st.columns(len(items), gap="large")

  for col, (slot_idx, label, img) in zip(cols, items):
    pil_img = img.convert("RGB")
    rgb_uint8 = np.array(pil_img)

    tensor = preprocess_fn([pil_img])
    if tensor is None:
      continue
    if tensor.ndim == 3:
      tensor = tensor.unsqueeze(0)
    input_tensor = tensor.to(device)

    chosen_class = int(preds_map[slot_idx]) if slot_idx in preds_map else None

    overlay_rgb, active_class = dr_classifier.gradcam_overlay(
        x=input_tensor,
        display_rgb_uint8=rgb_uint8,
        target_class=chosen_class,
    )

    class_label = (
        class_names[active_class]
        if class_names and active_class in class_names
        else DR_LABELS.get(active_class, f"Class {active_class}")
    )

    with col:
      with st.container(border=True):
        st.markdown(f"**{label}**")
        st.caption(f"Explaining Stage 02 Class: `{active_class}` — **{class_label}**")
        st.image(
            resize_for_display(overlay_rgb, DISPLAY_SIZE),
            caption=f"{label} — Grad-CAM ({class_label})",
            width=DISPLAY_SIZE[0],
        )

  with st.expander("How to read this Grad-CAM explanation", expanded=True):
    st.markdown(
        "- **Red / yellow (warm):** Regions that contributed most to the Stage 02 predicted class.\n"
        "- **Blue / purple (cool):** Regions with minimal influence on the prediction.\n"
        "- *Note:* Visual model attention for review support, not a clinical diagnosis on its own."
    )


# --- Main App Flow ---
apply_clinical_theme()

with st.sidebar:
  st.markdown("## Display & Grading Settings")
  display_w = st.slider(
      "Display Width (px)", min_value=180, max_value=480, value=DISPLAY_SIZE[0], step=20
  )
  display_h = st.slider(
      "Display Height (px)", min_value=180, max_value=480, value=DISPLAY_SIZE[1], step=20
  )
  DISPLAY_SIZE = (display_w, display_h)
  st.divider()
  st.markdown("**DR Severity Classes (0–4)**")
  for idx, name in DR_LABELS.items():
    st.markdown(f"- `{idx}`: **{name}**")

st.markdown(
    """
    <div class="hero-card">
        <h1>Diabetic Retinopathy Screening &amp; Explainability</h1>
        <p>Left &amp; right retinal scan preprocessing, Stage 02 severity grading with timing, and class-matched Grad-CAM</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("preprocessed_images", [None, None])
st.session_state.setdefault("stage02_preds", {})

raw_images = load_raw_retina_uploads()

if st.button("Preprocess and Classify", type="primary", key="btn_preprocess_classify"):
  run_preprocess_and_display(raw_images)

prep_images = st.session_state["preprocessed_images"]
display_preprocessed_images(prep_images)

stage01_model = None
stage02_model = None
stage02_preds = st.session_state.get("stage02_preds", {})

if any(img is not None for img in prep_images):
  try:
    model_dir = download_model_dir(STAGE01_MODEL_HANDLE)
    weight_file = next(model_dir.rglob("*.pth"), None)
    if weight_file is None or not os.path.exists(weight_file):
      st.error(f"No .pth weight file found inside `{model_dir}`.")
    else:
      stage01_model = load_pytorch_model(str(weight_file))
      model_prediction(stage01_model, prep_images)
  except Exception as e:
    st.error(f"Error loading stage 01 model: {e}")

  try:
    stage02_dir = download_model_dir(STAGE02_MODEL_HANDLE)
    stage02_weight = next(stage02_dir.rglob("*.pth"), None)
    if stage02_weight is None or not os.path.exists(stage02_weight):
      st.error(f"No .pth weight file found inside `{stage02_dir}`.")
    else:
      stage02_model = load_stage02_model(str(stage02_weight), device=device)
      stage02_preds = run_stage02_prediction(stage02_model, prep_images)
  except Exception as e:
    st.error(f"Error loading stage 02 model: {e}")

  if stage02_model is not None:
    try:
      render_gradcam_explanation(
          dr_classifier=stage02_model,
          retina_output=prep_images,
          preprocess_fn=to_batch_tensor,
          device=device,
          class_names=DR_LABELS,
          stage02_preds=stage02_preds,
      )
    except Exception as e:
      st.error(f"Could not generate Grad-CAM explanation: {e}")
else:
  st.info(
      "Upload your left and/or right retinal image and click **Preprocess and Classify** "
      "to run preprocessing and Stage 02 severity grading."
  )