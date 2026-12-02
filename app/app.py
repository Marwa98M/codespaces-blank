import os
from pathlib import Path
import kagglehub
import numpy as np
from PIL import Image
import streamlit as st
import torch
from model import UNetEfficientNetLesionSegmenter, MaskGuidedDRClassifier

STAGE01_MODEL_HANDLE = "marwam98/best-unet-model/other/default"
STAGE02_MODEL_HANDLE = "marwam98/best-stage02-ddr-classifier/other/default"
TARGET_SIZE = (800, 800)
device = 'cpu'

DR_LABELS = {
    0: "no-dr",
    1: "mild",
    2: "moderate",
    3: "severe",
    4: "pdr",
    5: "ungradable",
}


def load_RL_retina():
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

  img_1 = img_2 = None
  if file_1 is not None:
    img_1 = (
        Image.open(file_1)
        .convert("RGB")
        .resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    )
  if file_2 is not None:
    img_2 = (
        Image.open(file_2)
        .convert("RGB")
        .resize(TARGET_SIZE, Image.Resampling.LANCZOS)
    )

  out_1, out_2 = st.columns(2)
  with out_1:
    if img_1 is not None:
      st.image(img_1, caption=file_1.name, use_container_width=True)
      st.write(f"Size: {img_1.size} | Mode: {img_1.mode}")
  with out_2:
    if img_2 is not None:
      st.image(img_2, caption=file_2.name, use_container_width=True)
      st.write(f"Size: {img_2.size} | Mode: {img_2.mode}")

  return [img_1, img_2]


@st.cache_resource(show_spinner="Downloading model from Kaggle...")
def download_model_dir(handle: str) -> Path:
  model_dir = Path(kagglehub.model_download(handle))
  files = [p for p in model_dir.rglob("*") if p.is_file()]
  #st.write("Downloaded files:", [str(p.relative_to(model_dir)) for p in files])
  return model_dir


@st.cache_resource(show_spinner="Loading PyTorch model...")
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


def to_batch_tensor(images: list[Image.Image | None]) -> torch.Tensor | None:
  valid_imgs = [img for img in images if img is not None]
  if not valid_imgs:
    return None
  arrays = [np.asarray(img, dtype=np.float32) / 255.0 for img in valid_imgs]
  # (B, H, W, C) -> (B, C, H, W)
  tensor = torch.from_numpy(np.stack(arrays, axis=0)).permute(0, 3, 1, 2)
  return tensor


def model_prediction(model, images: list[Image.Image | None]):
  batch = to_batch_tensor(images)
  if batch is None:
    st.info("Upload at least one image to run prediction.")
    return

  thresh_tensor = torch.tensor(
      [0.6, 0.7, 0.7, 0.25], dtype=torch.float32
  ).view(1, -1, 1, 1)
  with torch.no_grad():
    logits = model(batch)
    probs = torch.sigmoid(logits)
    preds = (probs > thresh_tensor).float()
  st.caption(f"Predictions shape: `{tuple(preds.shape)}`")


@st.cache_resource(show_spinner="Loading Stage 02 DDR classifier...")
def load_stage02_model(
    weights_path: str,
    stage1_weights_path: str | None = None,
    device: str = "cpu",
):
  model = MaskGuidedDRClassifier(
      backbone_name="efficientnet_b0",  # match the backbone used when saving Stage 02
      stage1_checkpoint_path=stage1_weights_path,
      num_classes=6,
      pretrained=False,  # avoid extra ImageNet download when loading checkpoint weights
      device=device,
  ).to(device)
  state_dict = torch.load(weights_path, map_location=device)
  if isinstance(state_dict, dict) and "state_dict" in state_dict:
    state_dict = state_dict["state_dict"]
  model.load_state_dict(state_dict)
  model.eval()
  return model

def run_stage02_prediction(model, images: list[Image.Image | None]):
  batch = to_batch_tensor(images)
  if batch is None:
    return

  # If Stage 02 expects a different input resolution than (800, 800), resize `batch` here
  # e.g., batch = torch.nn.functional.interpolate(batch, size=(224, 224), mode="bilinear", align_corners=False)

  with torch.no_grad():
    logits = model(batch)
    probs = torch.softmax(logits, dim=-1)
    pred_classes = torch.argmax(probs, dim=-1)
    
    pred_list = pred_classes.tolist()
    #st.write("Stage 02 predicted classes:", pred_classes.tolist())
    st.subheader("Stage 02 Classification Results")
    for idx, cls_idx in enumerate(pred_list, start=1):
        label = DR_LABELS.get(cls_idx, f"unknown ({cls_idx})")
        st.write(f"**Image {idx}:** `{cls_idx}` — **{label}**")
    final_cls_idx = max(pred_list)
    final_label = DR_LABELS.get(final_cls_idx, f"unknown ({final_cls_idx})")
    st.success(f"**Final Result (Max Across Uploaded Images):** `{final_cls_idx}` — **{final_label}**")


st.title("Load Photo from Desktop")

images = [None, None]
try:
  images = load_RL_retina()
except Exception as e:
  st.error(f"Error loading images: {e}")

try:
  model_dir = download_model_dir(STAGE01_MODEL_HANDLE)
  # Update pattern if your weights use .pt or another filename
  weight_file = next(model_dir.rglob("*.pth"), None)
  if weight_file is None or not os.path.exists(weight_file):
    st.error(f"No .pth weight file found inside `{model_dir}`.")
  else:
    model = load_pytorch_model(str(weight_file))
    model_prediction(model, images)
except Exception as e:
  st.error(f"Error loading stage 01 model: {e}")

try:
  stage02_dir = download_model_dir(STAGE02_MODEL_HANDLE)
  stage02_weight = next(stage02_dir.rglob("*.pth"), None)
  if stage02_weight is None or not os.path.exists(stage02_weight):
    st.error(f"No .pth weight file found inside `{stage02_dir}`.")
  else:
    stage02_model = load_stage02_model(str(stage02_weight))
    run_stage02_prediction(stage02_model, images)
except Exception as e:
  st.error(f"Error loading stage 02 model: {e}")

