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
DISPLAY_SIZE = (260, 200)  # Fixed width x height (260x200)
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

SEVERITY_STYLES = {
    0: {"accent": "#22c55e", "bg": "rgba(34, 197, 94, 0.12)", "text": "#4ade80"},
    1: {"accent": "#eab308", "bg": "rgba(234, 179, 8, 0.12)", "text": "#facc15"},
    2: {"accent": "#f97316", "bg": "rgba(249, 115, 22, 0.14)", "text": "#fb923c"},
    3: {"accent": "#ef4444", "bg": "rgba(239, 68, 68, 0.14)", "text": "#f87171"},
    4: {"accent": "#e11d48", "bg": "rgba(225, 29, 72, 0.16)", "text": "#fb7185"},
}


def apply_dark_theme():
  st.set_page_config(
      page_title="Diabetic Retinopathy Screening",
      page_icon="🩺",
      layout="wide",
      initial_sidebar_state="collapsed",
  )
  st.markdown(
      """
      <style>
      @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600&family=Space+Grotesk:wght@600;700&display=swap');

      [data-testid="stSidebar"], [data-testid="collapsedControl"] {
          display: none !important;
      }
      .stApp {
          background-color: #0e1117;
          color: #f1f5f9;
          font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
      }
      h1, h2, h3, .stMarkdown h3 {
          font-family: 'Space Grotesk', 'Inter', sans-serif !important;
          letter-spacing: -0.02em;
      }
      code, .stCode, pre {
          font-family: 'JetBrains Mono', monospace !important;
      }
      .app-header {
          padding: 0.25rem 0 1.05rem 0;
          border-bottom: 1px solid #262b36;
          margin-bottom: 1.25rem;
      }
      .app-header h1 {
          color: #f8fafc !important;
          font-size: 1.85rem !important;
          font-weight: 700 !important;
          margin: 0 0 0.25rem 0 !important;
      }
      .app-header p {
          color: #94a3b8 !important;
          font-size: 0.96rem !important;
          margin: 0 !important;
      }
      div.stButton > button,
      div.stButton > button[kind="primary"],
      div.stButton > button[kind="secondary"] {
          background-color: #161b22 !important;
          color: #f8fafc !important;
          border: 1px solid #30363d !important;
          border-radius: 8px !important;
          padding: 0.55rem 1.25rem !important;
          font-family: 'Inter', sans-serif !important;
          font-weight: 600 !important;
          letter-spacing: 0.01em;
          transition: background-color 0.15s ease, border-color 0.15s ease;
      }
      div.stButton > button:hover,
      div.stButton > button[kind="primary"]:hover,
      div.stButton > button[kind="secondary"]:hover {
          background-color: #21262d !important;
          border-color: #6e7681 !important;
          color: #ffffff !important;
      }
      </style>
      """,
      unsafe_allow_html=True,
  )


def resize_for_display(
    img: Image.Image | np.ndarray, size: tuple[int, int] = DISPLAY_SIZE
) -> Image.Image:
  """Resizes an image to 260x200 (width x height) for display."""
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
  st.subheader("Upload Retinal Images")
  col1, col2 = st.columns(2, gap="large")
  with col1:
    file_1 = st.file_uploader(
        "Choose your left retinal image",
        type=["png", "jpg", "jpeg", "webp"],
        key="photo_left",
    )
  with col2:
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

  if raw_1 is not None or raw_2 is not None:
    out_1, out_2 = st.columns(2, gap="large")
    with out_1:
      if raw_1 is not None:
        st.image(
            resize_for_display(raw_1),
            caption=f"Left Retinal Image ({file_1.name})",
            width=DISPLAY_SIZE[0],
        )
    with out_2:
      if raw_2 is not None:
        st.image(
            resize_for_display(raw_2),
            caption=f"Right Retinal Image ({file_2.name})",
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

  with st.spinner("Preprocessing and classifying..."):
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
  """Displays preprocessed left/right images at 260x200."""
  if not prep_images or all(img is None for img in prep_images):
    return

  st.subheader("Preprocessed Images")
  c1, c2 = st.columns(2, gap="large")
  with c1:
    if prep_images[0] is not None:
      st.image(
          resize_for_display(prep_images[0]),
          caption="Preprocessed Left Retinal Image",
          width=DISPLAY_SIZE[0],
      )
  with c2:
    if prep_images[1] is not None:
      st.image(
          resize_for_display(prep_images[1]),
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
  """Stage 01 segmentation output commented out."""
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
  #   preds = (probs > thresh_tensor).bool()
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
  """Runs Stage 02 classification (classes 0-4) with collapsible timing & probability details."""
  valid_pairs = list(iter_valid_images(images))
  if not valid_pairs:
    return {}

  batch = to_batch_tensor(images)
  # t_start = time.perf_counter()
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

  st.subheader("Classification Results")
  cols = st.columns(len(valid_pairs), gap="large")
  for col, (batch_idx, (slot_idx, _)) in enumerate(
      zip(range(len(valid_pairs)), valid_pairs)
  ):
    cls_idx = int(pred_list[batch_idx])
    preds_by_slot[slot_idx] = cls_idx
    p_vec = probs_0_4[batch_idx]
    label = DR_LABELS.get(cls_idx, f"unknown ({cls_idx})")
    eye_title = eye_names.get(slot_idx, f"Image {slot_idx}")
    eye_style = SEVERITY_STYLES.get(
        cls_idx, {"accent": "#64748b", "bg": "rgba(100,116,139,0.12)", "text": "#e2e8f0"}
    )

    with cols[col]:
      with st.container(border=True):
        st.markdown(
            f"**{eye_title}:** `{cls_idx}` — "
            f"<span style='color:{eye_style['text']}; font-weight:700;'>{label.upper()}</span>",
            unsafe_allow_html=True,
        )
        with st.expander("View prediction details"):
          st.write(f"Inference time: **{per_img_ms:.1f} ms**")
          st.write(
              "Probabilities (0–4): "
              + " · ".join(
                  f"{DR_LABELS[i]}: {p_vec[i].item():.2f}"
                  for i in range(len(DR_LABELS))
              )
          )

  final_cls_idx = max(pred_list)
  final_label = DR_LABELS.get(final_cls_idx, f"unknown ({final_cls_idx})")
  sev = SEVERITY_STYLES.get(
      final_cls_idx, {"accent": "#64748b", "bg": "#161b22", "text": "#f8fafc"}
  )
  st.markdown(
      f"""
      <div style="
          background-color: {sev['bg']};
          border: 1px solid {sev['accent']};
          border-left: 5px solid {sev['accent']};
          border-radius: 10px;
          padding: 0.95rem 1.2rem;
          margin: 0.85rem 0;
          color: #f8fafc;
      ">
          <strong>Final Result (Max Across Uploaded Images):</strong>
          <code>{final_cls_idx}</code> —
          <strong style="color:{sev['text']}; font-size:1.05rem;">{final_label.upper()}</strong>
          <br>
          <span style="color:#cbd5e1; font-size:0.9rem;">
              Avg. Prediction Time / Image: <strong>{per_img_ms:.1f} ms</strong>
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
    return

  st.subheader("Visual Explanation (Grad-CAM)")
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
        st.caption(f"Explaining Class: `{active_class}` — **{class_label.upper()}**")
        st.image(
            resize_for_display(overlay_rgb),
            caption=f"{label} — Grad-CAM ({class_label})",
            width=DISPLAY_SIZE[0],
        )

  with st.expander("How to read this Grad-CAM explanation", expanded=False):
    st.markdown(
        "- **Warm colors (red / yellow):** Regions that contributed most to the Stage 02 predicted class.\n"
        "- **Cool colors (blue / purple):** Regions with minimal influence on the prediction.\n"
        "- *Note:* Visual model attention for review support, not a clinical diagnosis on its own."
    )


# --- Main App Flow ---
apply_dark_theme()

st.markdown(
    """
    <div class="app-header">
        <h1>Diabetic Retinopathy Screening &amp; Explainability</h1>
        <p>Left &amp; right retinal scan preprocessing, severity grading, and Grad-CAM visualization</p>
    </div>
    """,
    unsafe_allow_html=True,
)

st.session_state.setdefault("preprocessed_images", [None, None])
st.session_state.setdefault("stage02_preds", {})

raw_images = load_raw_retina_uploads()

if st.button("Preprocess and Classify", type="primary", key="btn_preprocess_classify"):
  t_start = time.perf_counter()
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
      "Upload your left and/or right retinal image and click **Preprocess and Classify**."
  )