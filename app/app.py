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
      (file_2.name, file_2.size) if