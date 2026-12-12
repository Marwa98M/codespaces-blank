import cv2
import numpy as np
from PIL import Image, ImageFile
import torch

ImageFile.LOAD_TRUNCATED_IMAGES = True


def _to_bgr_array(image: Image.Image | np.ndarray | str) -> np.ndarray | None:
    """Converts a PIL Image (RGB), NumPy array (RGB or BGR), or file path into a BGR uint8 array."""
    if image is None:
        return None

    if isinstance(image, str):
        with Image.open(image) as p_img:
            rgb = np.array(p_img.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image, Image.Image):
        rgb = np.array(image.convert("RGB"), dtype=np.uint8)
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

    if isinstance(image, np.ndarray):
        arr = image
        if arr.dtype != np.uint8:
            if arr.max() <= 1.0:
                arr = np.clip(arr * 255.0, 0, 255).astype(np.uint8)
            else:
                arr = np.clip(arr, 0, 255).astype(np.uint8)
        if arr.ndim == 2:
            return cv2.cvtColor(arr, cv2.COLOR_GRAY2BGR)
        if arr.ndim == 3 and arr.shape[2] == 3:
            # Assume incoming NumPy arrays from PIL/Streamlit are RGB unless already BGR
            return cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)

    raise ValueError("Unsupported image input. Expected PIL.Image, np.ndarray, file path, or None.")


def crop_image_and_masks(img_bgr, masks=None, target_size=(512, 512), tol=7):
    """Step 1: Bounding Border Crop to remove dark rectangular camera margins."""
    h, w = img_bgr.shape[:2]
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    mask_bg = gray > tol

    if np.any(mask_bg):
        row_mask = mask_bg.any(axis=1)
        col_mask = mask_bg.any(axis=0)
        ymin, ymax = np.where(row_mask)[0][0], np.where(row_mask)[0][-1]
        xmin, xmax = np.where(col_mask)[0][0], np.where(col_mask)[0][-1]
    else:
        ymin, ymax, xmin, xmax = 0, h - 1, 0, w - 1

    cropped_img = img_bgr[ymin : ymax + 1, xmin : xmax + 1]

    if masks is None:
        cropped_masks = None
    elif isinstance(masks, list):
        cropped_masks = [m[ymin : ymax + 1, xmin : xmax + 1] for m in masks]
    elif masks.ndim == 3:
        cropped_masks = masks[ymin : ymax + 1, xmin : xmax + 1, :]
    else:
        cropped_masks = masks[ymin : ymax + 1, xmin : xmax + 1]

    if target_size is not None:
        cropped_img = cv2.resize(cropped_img, target_size, interpolation=cv2.INTER_AREA)
        if masks is not None:
            if isinstance(masks, list):
                cropped_masks = [
                    cv2.resize(m, target_size, interpolation=cv2.INTER_NEAREST) for m in cropped_masks
                ]
            elif cropped_masks.ndim == 3:
                cropped_masks = cv2.resize(cropped_masks, target_size, interpolation=cv2.INTER_NEAREST)
            else:
                cropped_masks = cv2.resize(cropped_masks, target_size, interpolation=cv2.INTER_NEAREST)

    return cropped_img, cropped_masks


def apply_ben_graham_filter(img_bgr, sigmaX=10):
    """Step 2: Ben Graham Filter (Subtracts local weighted Gaussian blur)."""
    img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
    blurred = cv2.GaussianBlur(img_rgb, (0, 0), sigmaX)
    ben_img = cv2.addWeighted(img_rgb, 4.0, blurred, -4.0, 128.0)
    ben_img = np.clip(ben_img, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ben_img, cv2.COLOR_RGB2BGR)


def apply_green_clahe(img_bgr, clip_limit=2.0, tile_grid_size=(8, 8)):
    """Step 3: Green-Channel CLAHE (Contrast Limited Adaptive Histogram Equalization)."""
    b, g, r = cv2.split(img_bgr)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    g_clahe = clahe.apply(g)
    return cv2.merge([b, g_clahe, r])


def apply_kmeans_roi(img_bgr, k=3):
    """Step 4: K-Means Intensity Clustering (Lesion ROI Isolation)."""
    data = img_bgr.reshape((-1, 3)).astype(np.float32)
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 10, 1.0)
    _, labels, centers = cv2.kmeans(data, k, None, criteria, 10, cv2.KMEANS_RANDOM_CENTERS)
    centers = np.uint8(centers)
    segmented = centers[labels.flatten()].reshape(img_bgr.shape)
    return cv2.addWeighted(img_bgr, 0.7, segmented, 0.3, 0)


def apply_kmeans_edges(img_bgr):
    """Step 5: K-Means Canny Edge Overlay (Structural Boundary Overlay)."""
    gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 50, 150)
    edges_bgr = cv2.cvtColor(edges, cv2.COLOR_GRAY2BGR)
    return cv2.addWeighted(img_bgr, 0.8, edges_bgr, 0.2, 0)


def preprocess_winning_pipeline(img_bgr, masks=None, target_size=(512, 512)):
    """Executes the winning 5-step preprocessing sequence on a single BGR image."""
    cropped_img, cropped_masks = crop_image_and_masks(img_bgr, masks, target_size=target_size)
    ben_img = apply_ben_graham_filter(cropped_img)
    clahe_img = apply_green_clahe(ben_img)
    roi_img = apply_kmeans_roi(clahe_img)
    final_img = apply_kmeans_edges(roi_img)
    return final_img, cropped_masks


def preprocess_two_images(
    image_1,
    image_2,
    target_size=(512, 512),
    return_type="pil",
    normalize_imagenet=False,
):
    """
    Preprocesses two input images (either or both can be None).

    Args:
        image_1: First image (PIL.Image, np.ndarray, path, or None).
        image_2: Second image (PIL.Image, np.ndarray, path, or None).
        target_size: (width, height) tuple for resizing after border cropping.
        return_type: "pil" -> list of 2 PIL RGB Images (or None),
                     "bgr" -> list of 2 BGR uint8 arrays (or None),
                     "tensor" -> stacked torch.Tensor of shape (N, 3, H, W) for valid images (or None).
        normalize_imagenet: When return_type="tensor", whether to apply ImageNet mean/std normalization.
    """
    processed_rgb = []
    processed_bgr = []

    for img in (image_1, image_2):
        bgr = _to_bgr_array(img)
        if bgr is None:
            processed_rgb.append(None)
            processed_bgr.append(None)
            continue

        out_bgr, _ = preprocess_winning_pipeline(bgr, masks=None, target_size=target_size)
        out_rgb = cv2.cvtColor(out_bgr, cv2.COLOR_BGR2RGB)
        processed_bgr.append(out_bgr)
        processed_rgb.append(out_rgb)

    if return_type == "bgr":
        return processed_bgr

    if return_type == "pil":
        return [
            Image.fromarray(rgb) if rgb is not None else None
            for rgb in processed_rgb
        ]

    if return_type == "tensor":
        valid_rgbs = [rgb for rgb in processed_rgb if rgb is not None]
        if not valid_rgbs:
            return None
        arrays = [rgb.astype(np.float32) / 255.0 for rgb in valid_rgbs]
        tensor = torch.from_numpy(np.stack(arrays, axis=0)).permute(0, 3, 1, 2)
        if normalize_imagenet:
            mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)
            tensor = (tensor - mean) / std
        return tensor

    raise ValueError("return_type must be one of: 'pil', 'bgr', or 'tensor'.")