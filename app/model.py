import glob
import os
import segmentation_models_pytorch as smp
import timm
import torch
import torch.nn as nn
import torch.nn.functional as F
import kagglehub
import cv2
import numpy as np



class UNetEfficientNetLesionSegmenter(nn.Module):
    """U-Net Architecture with Pre-trained EfficientNet-B0 Encoder & 2D Spatial Dropout."""
    def __init__(
        self,
        encoder_name="efficientnet-b0",
        encoder_weights="imagenet",
        in_channels=3,
        classes=4,
        dropout=0.2,
    ):
        super(UNetEfficientNetLesionSegmenter, self).__init__()
        self.unet = smp.Unet(
            encoder_name=encoder_name,
            encoder_weights=encoder_weights,
            in_channels=in_channels,
            classes=classes,
        )
        self.drop = nn.Dropout2d(p=dropout) if dropout > 0 else nn.Identity()

    def forward(self, x):
        features = self.unet.encoder(x)
        decoder_output = self.unet.decoder(features)
        decoder_output = self.drop(decoder_output)
        masks = self.unet.segmentation_head(decoder_output)
        return masks



class MaskGuidedDRClassifier(nn.Module):
    """
    Stage 02 Classifier with Multi-Backbone Support.
    Supports:
      - 'efficientnet_b0'
      - 'resnet50'
      - 'densenet121'
      - 'vit_base_patch16_224'
    """
    def __init__(
        self,
        backbone_name='efficientnet_b0',
        stage1_checkpoint_path=None,
        calibrated_thresholds=[0.60, 0.70, 0.70, 0.25],
        num_classes=6, # 6 Classes (0-5) for DDR Internal Evaluation
        freeze_stage1=True,
        dropout_rate=0.3,
        pretrained=True,
        device='cpu'
    ):
        super(MaskGuidedDRClassifier, self).__init__()
        self.device = device
        self.backbone_name = backbone_name
        self.thresholds = torch.tensor(calibrated_thresholds, device=device).view(1, 4, 1, 1)

        # 1. Load Frozen Stage 01 Teacher
        self.stage1_segmenter = UNetEfficientNetLesionSegmenter(in_channels=3, classes=4)
        # Three lines added
        model_dir = kagglehub.model_download("marwam98/best-unet-model/other/default")
        pth_files = glob.glob(os.path.join(model_dir, "**", "*.pth"), recursive=True)
        stage1_checkpoint_path = pth_files[0] if pth_files else None

        resolved_ckpt = None
        stage1_candidates = [
            stage1_checkpoint_path,
            '/kaggle/input/models/marwam98/best-unet-model/other/default/1',
            '/kaggle/input/models/marwam98/best-unet-model/other/default/1/best_unet_idrid.pth',
            'best_unet_idrid.pth',
            '/kaggle/working/best_unet_idrid.pth',
            '/content/best_unet_idrid.pth',
            '/content/drive/MyDrive/Colab Notebooks/best_unet_idrid.pth'
        ]

        for c in stage1_candidates:
            if c and os.path.exists(c):
                if os.path.isdir(c):
                    pth_files = glob.glob(os.path.join(c, "**", "*.pth"), recursive=True)
                    if pth_files:
                        resolved_ckpt = pth_files[0]
                        break
                elif os.path.isfile(c):
                    resolved_ckpt = c
                    break

        if resolved_ckpt:
            self.stage1_segmenter.load_state_dict(torch.load(resolved_ckpt, map_location=device))
            print(f"🔒 [Stage 02 Teacher] Successfully loaded frozen Stage 01 U-Net from '{resolved_ckpt}'.")
        else:
            print(f"⚠️ [Stage 02 Teacher] Stage 01 Checkpoint not found in candidates! Using initialized weights.")

        if freeze_stage1:
            for param in self.stage1_segmenter.parameters():
                param.requires_grad = False
            self.stage1_segmenter.eval()

        # 2. Dynamic Feature Extractor Backbone
        self.backbone = timm.create_model(backbone_name, pretrained=pretrained, num_classes=0)

        # Infer backbone feature dimension
        if hasattr(self.backbone, 'num_features'):
            num_features = self.backbone.num_features
        elif hasattr(self.backbone, 'embed_dim'):
            num_features = self.backbone.embed_dim
        elif hasattr(self.backbone, 'head') and hasattr(self.backbone.head, 'in_features'):
            num_features = self.backbone.head.in_features
        else:
            with torch.no_grad():
                dummy_feat = self.backbone(torch.zeros(1, 3, 256, 256))
                num_features = dummy_feat.shape[1]

        # 3. Final Classification Head (6 Classes: 0, 1, 2, 3, 4, 5 for DDR)
        self.classifier = nn.Sequential(
            nn.Linear(num_features + 4, 256),
            nn.BatchNorm1d(256),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout_rate),
            nn.Linear(256, num_classes)
        )

    def forward(self, x):
        # 1. Infer 4-channel lesion probability maps from frozen Stage 01 U-Net
        with torch.no_grad():
            lesion_logits = self.stage1_segmenter(x)
            lesion_probs = torch.sigmoid(lesion_logits) # (B, 4, H, W)
            calibrated_masks = (lesion_probs > self.thresholds).float()

        # 2. Extract global image feature representation from chosen backbone
        # If backbone is Vision Transformer (ViT), dynamically resize x to 224x224 to match native 16x16 patch embeddings
        if 'vit' in self.backbone_name.lower() and (x.shape[2] != 224 or x.shape[3] != 224):
            x_backbone = F.interpolate(x, size=(224, 224), mode='bilinear', align_corners=False)
        else:
            x_backbone = x
            
        global_features = self.backbone(x)
        if global_features.ndim > 2:
            global_features = global_features.mean(dim=(2, 3))

        # 3. Compute lesion area embedding (Global Average Pool of calibrated lesion masks)
        lesion_embeddings = calibrated_masks.mean(dim=(2, 3)) # (B, 4)

        # 4. Fuse global features with localized lesion embeddings
        fused_features = torch.cat([global_features, lesion_embeddings], dim=1) # (B, num_features + 4)

        # 5. Output 6-class DR severity logits
        logits = self.classifier(fused_features)
        return logits

    def _get_backbone_target_layer(self):
        """Return the last Conv2d layer inside self.backbone for CNN backbones."""
        if "vit" in self.backbone_name.lower():
            raise ValueError(
                f"Standard spatial Conv2d Grad-CAM is not supported for '{self.backbone_name}'."
            )

        last_conv = None
        for module in self.backbone.modules():
            if isinstance(module, torch.nn.Conv2d):
                last_conv = module
        return last_conv

    def gradcam_overlay(self, x, display_rgb_uint8, target_class=None):
        """
        Compute Grad-CAM from self.backbone for input tensor x (1, 3, H, W).
        Returns (overlay_rgb_uint8, target_class_int).
        """
        target_layer = self._get_backbone_target_layer()
        if target_layer is None:
            raise ValueError(f"No Conv2d layer found in backbone '{self.backbone_name}'.")

        activations = []
        gradients = []

        def forward_hook(_, __, output):
            activations.append(output)

        def backward_hook(_, __, grad_output):
            gradients.append(grad_output[0])

        fwd_handle = target_layer.register_forward_hook(forward_hook)
        bwd_handle = target_layer.register_full_backward_hook(backward_hook)

        prev_training = self.training
        self.eval()

        try:
            self.zero_grad(set_to_none=True)
            with torch.enable_grad():
                logits = self(x)
                if target_class is None:
                    target_class = int(logits.argmax(dim=1).item())
                score = logits[:, target_class].sum()
                score.backward()

            act = activations[0].detach()
            grad = gradients[0].detach()

            weights = grad.mean(dim=(2, 3), keepdim=True)
            cam = torch.relu((weights * act).sum(dim=1, keepdim=True))
            cam_np = cam.squeeze().cpu().numpy()

            if cam_np.max() > cam_np.min():
                cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min() + 1e-8)
            else:
                cam_np = np.zeros_like(cam_np, dtype=np.float32)

            h_img, w_img = display_rgb_uint8.shape[:2]
            cam_resized = cv2.resize(cam_np, (w_img, h_img))
            heatmap_bgr = cv2.applyColorMap(np.uint8(255 * cam_resized), cv2.COLORMAP_JET)
            heatmap_rgb = cv2.cvtColor(heatmap_bgr, cv2.COLOR_BGR2RGB)

            overlay = (
                0.6 * display_rgb_uint8.astype(np.float32)
                + 0.4 * heatmap_rgb.astype(np.float32)
            )
            return np.clip(overlay, 0, 255).astype(np.uint8), target_class
        finally:
            fwd_handle.remove()
            bwd_handle.remove()
            self.train(prev_training)
    