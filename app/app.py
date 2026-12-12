import os
from pathlib import Path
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


def iter_valid_images(images: list[Image.Image | None]):
  """Yields (1-based slot index, PIL.Image) for non-None images in order."""
  for slot_idx, img in enumerate(images, start=1):
    if img is not None:
      yield slot_idx, img


def load_raw_retina_uploads():
  """Loads raw uploaded images and clears stale preprocessed images if uploads change."""
  st.subheader("Load Two Photos")
  col1, col2 = st.columns(2)
  with col1:
    file_1 = st.file_uploader(
        "Choose first image",
        type=["png", "jpg", "jpeg", "webp"],
        key="photo_1",
    )
  with col2:
    file_2 = st.file_uploader(
        "Choose second image",
        type=["png", "jpg", "jpeg", "webp"],
        key="photo_2",
    )

  upload_signature = (
      (file_1.name, file_1.size) if file_1 is not None else None,
      (file_2.name, file_2.size) if file_2 is not None else None,
  )
  if st.session_state.get("upload_signature") != upload_signature:
    st.session_state["upload_signature"] = upload_signature
    st.session_state["preprocessed_images"] = [None, None]
    st.session_state["show_gradcam"] = False

  raw_1 = Image.open(file_1).convert("RGB") if file_1 is not None else None
  raw_2 = Image.open(file_2).convert("RGB") if file_2 is not None else None

  out_1, out_2 = st.columns(2)
  with out_1:
    if raw_1 is not None:
      st.image(
          raw_1,
          caption=f"Raw: {file_1.name}",
          use_container_width=True,
      )
  with out_2:
    if raw_2 is not None:
      st.image(
          raw_2,
          caption=f"Raw: {file_2.name}",
          use_container_width=True,
      )

  return [raw_1, raw_2]


def run_preprocess_and_display(raw_images: list[Image.Image | None]):
  """Preprocesses both uploaded images using preprocess_two_images and stores them."""
  raw_1, raw_2 = raw_images[0], raw_images[1]
  if raw_1 is None and raw_2 is None:
    st.warning("Upload at least one image before clicking Preprocess.")
    return None

  with st.spinner("Applying preprocessing pipeline..."):
    prep_1, prep_2 = preprocess_two_images(
        raw_1,
        raw_2,
        target_size=PREPROCESS_SIZE,
        return_type="pil",
    )

  st.session_state["preprocessed_images"] = [prep_1, prep_2]
  st.session_state["show_gradcam"] = False
  return [prep_1, prep_2]


def display_preprocessed_images(prep_images: list[Image.Image | None]):
  """Displays preprocessed images stored in session state."""
  if not prep_images or all(img is None for img in prep_images):
    return

  st.subheader("Preprocessed Images")
  c1, c2 = st.columns(2)
  with c1:
    if prep_images[0] is not None:
      st.image(
          prep_images[0],
          caption="Preprocessed Image 1",
          use_container_width=True,
      )
      st.write(
          f"Size: {prep_images[0].size} | Mode: {prep_images[0].mode}"
      )
  with c2:
    if prep_images[1] is not None:
      st.image(
          prep_images[1],
          caption="Preprocessed Image 2",
          use_container_width=True,
      )
      st.write(
          f"Size: {prep_images[1].size} | Mode: {prep_images[1].mode}"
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
  """Runs Stage 01 segmentation and displays detected lesion names per image."""
  valid_pairs = list(iter_valid_images(images))
  if not valid_pairs:
    return

  batch = to_batch_tensor(images)
  thresh_tensor = torch.tensor(
      [0.60, 0.70, 0.70, 0.25], dtype=torch.float32
  ).view(1, -1, 1, 1)

  with torch.no_grad():
    logits = model(batch)
    probs = torch.sigmoid(logits)
    preds = (probs > thresh_tensor).bool()  # shape: (N, 4, H, W)

  st.subheader("Stage 01 Detected Lesions")
  for batch_idx, (slot_idx, _) in enumerate(valid_pairs):
    detected = [
        LESION_LABELS[ch]
        for ch in range(preds.shape[1])
        if preds[batch_idx, ch].any().item()
    ]
    if detected:
      st.write(f"**Image {slot_idx}:** " + ", ".join(detected))
    else:
      st.write(f"**Image {slot_idx}:** No lesions detected above threshold")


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
  """Runs Stage 02 classification restricted to classes 0-4 (excluding ungradable)."""
  valid_pairs = list(iter_valid_images(images))
  if not valid_pairs:
    return

  batch = to_batch_tensor(images)
  with torch.no_grad():
    logits = dr_classifier(batch)
    logits_0_4 = logits[:, :5]
    probs_0_4 = torch.softmax(logits_0_4, dim=-1)
    pred_classes = torch.argmax(probs_0_4, dim=-1)

  pred_list = pred_classes.tolist()
  st.subheader("Stage 02 Classification Results (Classes 0–4)")
  for batch_idx, (slot_idx, _) in enumerate(valid_pairs):
    cls_idx = pred_list[batch_idx]
    p_vec = probs_0_4[batch_idx]
    label = DR_LABELS.get(cls_idx, f"unknown ({cls_idx})")
    st.write(f"**Image {slot_idx}:** `{cls_idx}` — **{label}**")
    st.caption(
        "Probabilities (0–4): "
        + ", ".join(
            f"{DR_LABELS[i]}: {p_vec[i].item():.2f}"
            for i in range(len(DR_LABELS))
        )
    )

  final_cls_idx = max(pred_list)
  final_label = DR_LABELS.get(final_cls_idx, f"unknown ({final_cls_idx})")
  st.success(
      f"**Final Result (Max Across Uploaded Images):** `{final_cls_idx}` —"
      f" **{final_label}**"
  )


def render_gradcam_explanation(
    dr_classifier,
    retina_output,
    preprocess_fn,
    device,
    class_names=None,
):
  """Renders Grad-CAM overlays for the preprocessed retinal images."""
  items = [
      (f"Image {slot_idx}", img)
      for slot_idx, img in iter_valid_images(retina_output)
  ]
  if not items:
    st.info("Preprocess retinal image(s) first to enable Grad-CAM explanation.")
    return

  if "show_gradcam" not in st.session_state:
    st.session_state.show_gradcam = False

  if st.button("Explain", key="btn_explain_gradcam"):
    st.session_state.show_gradcam = True

  if not st.session_state.show_gradcam:
    return

  cols = st.columns(len(items))
  for col, (label, img) in zip(cols, items):
    pil_img = img.convert("RGB")
    rgb_uint8 = np.array(pil_img)

    tensor = preprocess_fn([pil_img])
    if tensor is None:
      continue
    if tensor.ndim == 3:
      tensor = tensor.unsqueeze(0)
    input_tensor = tensor.to(device)

    overlay_rgb, pred_class = dr_classifier.gradcam_overlay(
        x=input_tensor,
        display_rgb_uint8=rgb_uint8,
        target_class=None,
    )

    class_label = (
        class_names[pred_class]
        if class_names and pred_class in class_names
        else DR_LABELS.get(pred_class, f"Class {pred_class}")
    )

    with col:
      st.subheader(label)
      st.caption(f"Predicted: {class_label}")
      st.image(
          overlay_rgb,
          caption=f"{label} — Grad-CAM ({class_label})",
          use_container_width=True,
      )

  with st.expander("How to read this Grad-CAM explanation", expanded=True):
    st.markdown(
        "- **Red / yellow (warm):** Regions that contributed most to the"
        " predicted class.\n"
        "- **Blue / purple (cool):** Regions with minimal influence on the"
        " prediction.\n"
        "- *Note:* Visual model attention for review support, not a clinical"
        " diagnosis on its own."
    )


# --- Main App Flow ---
st.title("Load Photo from Desktop")
st.session_state.setdefault("preprocessed_images", [None, None])

raw_images = load_raw_retina_uploads()

if st.button("Preprocess", type="primary", key="btn_preprocess"):
  run_preprocess_and_display(raw_images)

prep_images = st.session_state["preprocessed_images"]
display_preprocessed_images(prep_images)

stage01_model = None
stage02_model = None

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
      run_stage02_prediction(stage02_model, prep_images)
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
      )
    except Exception as e:
      st.error(f"Could not generate Grad-CAM explanation: {e}")
else:
  st.info(
      "Upload image(s) and click **Preprocess** to view preprocessed images"
      " and run predictions."
  )