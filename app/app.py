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


def model_prediction(model, images: list[Image.Image | None]):
  """Runs Stage 01 segmentation and displays detected lesion names per image."""
  batch = to_batch_tensor(images)
  if batch is None:
    return

  thresh_tensor = torch.tensor(
      [0.60, 0.70, 0.70, 0.25], dtype=torch.float32
  ).view(1, -1, 1, 1)

  with torch.no_grad():
    logits = model(batch)
    probs = torch.sigmoid(logits)
    preds = (probs > thresh_tensor).bool()  # shape: (N, 4, H, W)

  st.subheader("Stage 01 Detected Lesions")
  for idx in range(preds.shape[0]):
    detected = [
        LESION_LABELS[ch]
        for ch in range(preds.shape[1])
        if preds[idx, ch].any().item()
    ]
    if detected:
      st.write(f"**Image {idx + 1}:** " + ", ".join(detected))
    else:
      st.write(f"**Image {idx + 1}:** No lesions detected above threshold")


def run_stage02_prediction(dr_classifier, images: list[Image.Image | None]):
  """Runs Stage 02 classification restricted to classes 0-4 (excluding ungradable)."""
  batch = to_batch_tensor(images)
  if batch is None:
    return

  with torch.no_grad():
    logits = dr_classifier(batch)
    # Restrict to classes 0..4 (no-dr, mild, moderate, severe, pdr)
    logits_0_4 = logits[:, :5]
    probs_0_4 = torch.softmax(logits_0_4, dim=-1)
    pred_classes = torch.argmax(probs_0_4, dim=-1)

    pred_list = pred_classes.tolist()
    st.subheader("Stage 02 Classification Results (Classes 0–4)")
    for idx, (cls_idx, p_vec) in enumerate(zip(pred_list, probs_0_4), start=1):
      label = DR_LABELS.get(cls_idx, f"unknown ({cls_idx})")
      st.write(f"**Image {idx}:** `{cls_idx}` — **{label}**")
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