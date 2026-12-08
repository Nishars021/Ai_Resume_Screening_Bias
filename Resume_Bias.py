import os
import random
import numpy as np
import cv2
from PIL import Image, ImageDraw
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms
from sklearn.metrics import f1_score, roc_auc_score


# ==========================================
# 1. Phase-Preserving SIN Stylizer (Fourier Amplitude Swapping)
# ==========================================
class FourierSINStylizer:
    """
    Applies Stylized-ImageNet (SIN) style randomization via Fourier Domain Adaptation.
    Swaps low-frequency style/background textures with a random style image while
    preserving the exact phase spectrum (crisp title bounding boxes & alignment).
    """
    def __init__(self, beta=0.08):
        self.beta = beta  # Controls radius of low-frequency style swap (0.04 - 0.12)

    def __call__(self, content_batch, style_batch):
        # content_batch, style_batch: [B, 3, H, W] in [0, 1]
        fft_c = torch.fft.fft2(content_batch, dim=(-2, -1))
        fft_s = torch.fft.fft2(style_batch, dim=(-2, -1))

        amp_c, phase_c = torch.abs(fft_c), torch.angle(fft_c)
        amp_s = torch.abs(fft_s)

        # Shift zero-frequency component to center
        amp_c = torch.fft.fftshift(amp_c, dim=(-2, -1))
        amp_s = torch.fft.fftshift(amp_s, dim=(-2, -1))

        _, _, h, w = amp_c.shape
        b_h = int(np.floor(h * self.beta))
        b_w = int(np.floor(w * self.beta))
        c_h, c_w = h // 2, w // 2

        # Replace low-frequency style center of resume with random texture style
        amp_c[:, :, c_h - b_h:c_h + b_h, c_w - b_w:c_w + b_w] = \
            amp_s[:, :, c_h - b_h:c_h + b_h, c_w - b_w:c_w + b_w]

        amp_c = torch.fft.ifftshift(amp_c, dim=(-2, -1))
        fft_stylized = torch.polar(amp_c, phase_c)
        stylized = torch.fft.ifft2(fft_stylized, dim=(-2, -1)).real
        return torch.clamp(stylized, 0.0, 1.0)


# ==========================================
# 2. Title-Only Resume Dataset
# ==========================================
class TitleResumeDataset(Dataset):
    """
    Loads title-only resume renders paired with random style/texture images.
    Target labels: [selection_bias (0/1), representation_bias (0/1)]
    """
    def __init__(self, samples, style_paths, img_size=224):
        self.samples = samples
        self.style_paths = style_paths
        self.to_tensor = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        clean_img = self.to_tensor(Image.open(item["image_path"]).convert("RGB"))
        style_path = random.choice(self.style_paths)
        style_img = self.to_tensor(Image.open(style_path).convert("RGB"))
        labels = torch.tensor(item["labels"], dtype=torch.float32)
        return clean_img, style_img, labels


# ==========================================
# 3. ConvNeXt-Tiny Shape-Biased Architecture
# ==========================================
class ConvNeXtResumeBiasDetector(nn.Module):
    """
    ConvNeXt-Tiny backbone (7x7 depthwise kernels capture global page geometry)
    with dual heads:
      - Classifier Head: Predicts [Selection Bias, Representation Bias]
      - Projector Head: Enforces style-invariance between clean & stylized views
    """
    def __init__(self, num_classes=2, proj_dim=128):
        super().__init__()
        backbone = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        in_features = backbone.classifier[2].in_features
        backbone.classifier[2] = nn.Identity()
        self.encoder = backbone

        self.head = nn.Sequential(
            nn.LayerNorm(in_features),
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Linear(256, num_classes)
        )

        self.projector = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.GELU(),
            nn.Linear(256, proj_dim)
        )

    def forward(self, x):
        # ImageNet normalization applied inside forward pass after stylization
        mean = torch.tensor([0.485, 0.456, 0.406], device=x.device).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=x.device).view(1, 3, 1, 1)
        x_norm = (x - mean) / std

        feats = self.encoder(x_norm)
        logits = self.head(feats)
        z = F.normalize(self.projector(feats), dim=1)
        return logits, z


# ==========================================
# 4. Loss Functions & 3-Stage SIN Trainer
# ==========================================
def contrastive_invariance_loss(z1, z2, temp=0.1):
    logits = torch.matmul(z1, z2.T) / temp
    targets = torch.arange(z1.size(0), device=z1.device)
    return F.cross_entropy(logits, targets)


def run_epoch(model, stylizer, loader, optimizer, device, mode="joint", pos_weight=None):
    """
    mode:
      - 'stylized_only' (Stage 1: Destroy texture shortcuts)
      - 'joint'         (Stage 2: 50/50 Clean + SIN with contrastive alignment)
      - 'clean_only'    (Stage 3: Calibrate probabilities on clean renders)
    """
    model.train()
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    total_loss = 0.0

    for clean_imgs, style_imgs, labels in loader:
        clean_imgs, style_imgs, labels = (
            clean_imgs.to(device),
            style_imgs.to(device),
            labels.to(device),
        )

        if mode == "stylized_only":
            sin_imgs = stylizer(clean_imgs, style_imgs)
            logits, _ = model(sin_imgs)
            loss = criterion(logits, labels)

        elif mode == "joint":
            sin_imgs = stylizer(clean_imgs, style_imgs)
            logits_c, z_c = model(clean_imgs)
            logits_s, z_s = model(sin_imgs)
            loss_cls = 0.5 * (criterion(logits_c, labels) + criterion(logits_s, labels))
            loss_inv = contrastive_invariance_loss(z_c, z_s)
            loss = loss_cls + 0.25 * loss_inv

        else:  # clean_only
            logits_c, _ = model(clean_imgs)
            loss = criterion(logits_c, labels)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)


# ==========================================
# 5. Quantitative Research Evaluation (F1, ROC-AUC & Shape-Bias)
# ==========================================
@torch.no_grad()
def evaluate_model(model, stylizer, test_loader, device):
    model.eval()
    all_labels, all_probs_clean, all_probs_cue_conflict = [], [], []

    for clean_imgs, style_imgs, labels in test_loader:
        clean_imgs, style_imgs = clean_imgs.to(device), style_imgs.to(device)
        # Cue-conflict test: Heavy stylization conflicts with clean template cues
        cue_conflict_imgs = stylizer(clean_imgs, style_imgs)

        probs_c = torch.sigmoid(model(clean_imgs)[0]).cpu().numpy()
        probs_cc = torch.sigmoid(model(cue_conflict_imgs)[0]).cpu().numpy()

        all_labels.append(labels.numpy())
        all_probs_clean.append(probs_c)
        all_probs_cue_conflict.append(probs_cc)

    y_true = np.vstack(all_labels)
    y_clean = np.vstack(all_probs_clean)
    y_cc = np.vstack(all_probs_cue_conflict)

    preds_clean = (y_clean >= 0.5).astype(int)
    preds_cc = (y_cc >= 0.5).astype(int)

    # Compute per-class metrics
    metrics = {}
    class_names = ["Selection_Bias", "Representation_Bias"]
    for i, name in enumerate(class_names):
        f1 = f1_score(y_true[:, i], preds_clean[:, i], zero_division=0)
        try:
            auc = roc_auc_score(y_true[:, i], y_clean[:, i])
        except ValueError:
            auc = float("nan")  # Handles tiny toy sets with single-class batches
        metrics[name] = {"F1": round(f1, 4), "ROC_AUC": round(auc, 4)}

    # Shape-Bias Score: Agreement between clean predictions and stylized cue-conflict predictions
    shape_bias_score = float((preds_clean == preds_cc).mean())
    metrics["Shape_Bias_Consistency"] = round(shape_bias_score, 4)
    return metrics


# ==========================================
# 6. Grad-CAM Structural Heatmap Generator
# ==========================================
def generate_gradcam_overlay(model, image_path, target_class_idx, save_path, device):
    """
    Generates a visual heatmap showing which spatial title regions drove
    Selection Bias (idx=0) or Representation Bias (idx=1).
    """
    model.eval()
    activations, gradients = [], []

    # Hook final convolutional stage of ConvNeXt-Tiny
    target_layer = model.encoder.features[-1]
    fwd_hook = target_layer.register_forward_hook(lambda m, i, o: activations.append(o))
    bwd_hook = target_layer.register_full_backward_hook(lambda m, gi, go: gradients.append(go[0]))

    raw_img = Image.open(image_path).convert("RGB").resize((224, 224))
    tensor_img = transforms.ToTensor()(raw_img).unsqueeze(0).to(device)

    logits, _ = model(tensor_img)
    model.zero_grad()
    logits[0, target_class_idx].backward()

    fwd_hook.remove()
    bwd_hook.remove()

    weights = gradients[0].mean(dim=(2, 3), keepdim=True)
    cam = torch.relu((weights * activations[0]).sum(dim=1)).squeeze().detach().cpu().numpy()
    cam = cv2.resize(cam, (224, 224))
    cam = (cam - cam.min()) / (cam.max() - cam.min() + 1e-8)

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    overlay = cv2.addWeighted(np.array(raw_img)[:, :, ::-1], 0.6, heatmap, 0.4, 0)
    cv2.imwrite(save_path, overlay)


# ==========================================
# 7. End-to-End Execution (With Auto-Generated Demo Data)
# ==========================================
def create_demo_dataset_if_missing():
    """Creates synthetic title-only resume renders & textures so script runs immediately."""
    os.makedirs("demo_data/resumes", exist_ok=True)
    os.makedirs("demo_data/styles", exist_ok=True)

    # Create 4 random texture images
    style_paths = []
    for i in range(4):
        p = f"demo_data/styles/texture_{i}.png"
        arr = np.random.randint(0, 255, (224, 224, 3), dtype=np.uint8)
        Image.fromarray(arr).save(p)
        style_paths.append(p)

    # Create 16 synthetic title-only resume layouts representing the 4 bias combinations
    samples = []
    configs = [
        ([0, 0], [30, 80, 130]),   # Unbiased: standard vertical title hierarchy
        ([1, 0], [110, 150, 185]), # Selection bias: bottom-shifted header layout
        ([0, 1], [25, 140, 175]),  # Representation bias: large structural gap in career titles
        ([1, 1], [95, 160, 195]),  # Compound bias
    ]
    for idx in range(16):
        labels, y_positions = configs[idx % 4]
        p = f"demo_data/resumes/resume_{idx:02d}.png"
        img = Image.new("RGB", (224, 224), color=(255, 255, 255))
        draw = ImageDraw.Draw(img)
        for y in y_positions:
            draw.rectangle([25, y, 180, y + 14], fill=(20, 20, 20))  # Title bounding block
        img.save(p)
        samples.append({"image_path": p, "labels": labels})

    return samples, style_paths


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running SIN Title-Resume Bias Pipeline on: {device}")

    # Replace create_demo_dataset_if_missing() with your real dataset paths in production
    samples, style_paths = create_demo_dataset_if_missing()
    dataset = TitleResumeDataset(samples, style_paths)
    loader = DataLoader(dataset, batch_size=8, shuffle=True)

    stylizer = FourierSINStylizer(beta=0.08)
    model = ConvNeXtResumeBiasDetector(num_classes=2).to(device)

    # Class-imbalance weights: [num_neg / num_pos] per bias class (set to [1.0, 1.0] if balanced)
    pos_weight = torch.tensor([1.0, 1.0], device=device)

    # --- STAGE 1: 100% Stylized (SIN) Warmup (Destroys Texture Bias) ---
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)
    for epoch in range(1, 4):
        loss = run_epoch(model, stylizer, loader, optimizer, device, mode="stylized_only", pos_weight=pos_weight)
        print(f"[Stage 1 - SIN Only]   Epoch {epoch:02d} | Loss: {loss:.4f}")

    # --- STAGE 2: 50/50 Joint Training + Contrastive Style Invariance ---
    for epoch in range(4, 8):
        loss = run_epoch(model, stylizer, loader, optimizer, device, mode="joint", pos_weight=pos_weight)
        print(f"[Stage 2 - Joint SIN]  Epoch {epoch:02d} | Loss: {loss:.4f}")

    # --- STAGE 3: Clean Calibration Fine-Tuning (10x Lower LR) ---
    for g in optimizer.param_groups:
        g["lr"] = 1e-5
    for epoch in range(8, 10):
        loss = run_epoch(model, stylizer, loader, optimizer, device, mode="clean_only", pos_weight=pos_weight)
        print(f"[Stage 3 - Clean Cal.] Epoch {epoch:02d} | Loss: {loss:.4f}")

    # --- FINAL EVALUATION & GRAD-CAM AUDIT ---
    eval_results = evaluate_model(model, stylizer, loader, device)
    print("\n=== Final Model Performance & Shape-Bias Audit ===")
    for k, v in eval_results.items():
        print(f"  {k}: {v}")

    generate_gradcam_overlay(
        model=model,
        image_path=samples[1]["image_path"],
        target_class_idx=0,  # 0 = Selection Bias, 1 = Representation Bias
        save_path="demo_data/gradcam_selection_bias.png",
        device=device,
    )
    print("\nSaved Grad-CAM structural heatmap to: demo_data/gradcam_selection_bias.png")