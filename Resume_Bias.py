import os
import random
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models, transforms


# ==========================================
# 1. AdaIN Style Transfer (SIN Augmentation)
# ==========================================
class AdaINStylizer(nn.Module):
    """
    Applies Adaptive Instance Normalization in VGG feature space or image space
    to strip font/template textures while preserving title layout geometry.
    """
    def __init__(self, alpha=0.7):
        super().__init__()
        self.alpha = alpha
        vgg = models.vgg19(weights=models.VGG19_Weights.DEFAULT).features
        # Extract up to relu4_1 (layer 21)
        self.encoder = nn.Sequential(*list(vgg.children())[:21]).eval()
        for param in self.encoder.parameters():
            param.requires_grad = False

        # Lightweight decoder to reconstruct stylized image
        self.decoder = nn.Sequential(
            nn.ReflectionPad2d(1),
            nn.Conv2d(512, 256, 3),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(256, 128, 3),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(128, 64, 3),
            nn.ReLU(),
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.ReflectionPad2d(1),
            nn.Conv2d(64, 3, 3),
        )

    @staticmethod
    def adain(content_feat, style_feat, eps=1e-5):
        size = content_feat.size()
        c_mean = content_feat.view(size[0], size[1], -1).mean(dim=2).view(size[0], size[1], 1, 1)
        c_std = content_feat.view(size[0], size[1], -1).std(dim=2).view(size[0], size[1], 1, 1) + eps

        s_mean = style_feat.view(size[0], size[1], -1).mean(dim=2).view(size[0], size[1], 1, 1)
        s_std = style_feat.view(size[0], size[1], -1).std(dim=2).view(size[0], size[1], 1, 1) + eps

        normalized = (content_feat - c_mean) / c_std
        return normalized * s_std + s_mean

    @torch.no_grad()
    def forward(self, content_img, style_img):
        c_feat = self.encoder(content_img)
        s_feat = self.encoder(style_img)
        t = self.adain(c_feat, s_feat)
        t = self.alpha * t + (1 - self.alpha) * c_feat
        stylized = self.decoder(t)
        return torch.clamp(stylized, 0.0, 1.0)


# ==========================================
# 2. Joint Clean + Stylized Resume Dataset
# ==========================================
class TitleResumeBiasDataset(Dataset):
    """
    Returns paired (clean_image, style_reference_image, multi_label_target).
    Labels: [selection_bias (0/1), representation_bias (0/1)]
    """
    def __init__(self, samples, style_paths, img_size=224):
        """
        samples: list of dicts -> [{"image_path": str, "labels": [int, int]}, ...]
        style_paths: list of paths to random texture/art images (e.g., DTD or WikiArt)
        """
        self.samples = samples
        self.style_paths = style_paths
        self.transform = transforms.Compose([
            transforms.Resize((img_size, img_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                 std=[0.229, 0.224, 0.225]),
        ])

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        item = self.samples[idx]
        clean_img = Image.open(item["image_path"]).convert("RGB")
        style_path = random.choice(self.style_paths)
        style_img = Image.open(style_path).convert("RGB")

        clean_tensor = self.transform(clean_img)
        style_tensor = self.transform(style_img)
        labels = torch.tensor(item["labels"], dtype=torch.float32)

        return clean_tensor, style_tensor, labels


# ==========================================
# 3. Shape-Biased Multi-Task Classifier
# ==========================================
class ResumeBiasDetector(nn.Module):
    """
    ResNet-50 backbone with:
      - Head A: Multi-label classifier for [Selection Bias, Representation Bias]
      - Head B: Projection head for style-invariance contrastive alignment
    """
    def __init__(self, num_bias_classes=2, proj_dim=128):
        super().__init__()
        backbone = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
        in_features = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.encoder = backbone

        # Classification Head (Selection Bias & Representation Bias)
        self.classifier = nn.Sequential(
            nn.Dropout(0.3),
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, num_bias_classes)
        )

        # Contrastive Projection Head (Aligns clean & stylized structural embeddings)
        self.projector = nn.Sequential(
            nn.Linear(in_features, 256),
            nn.ReLU(),
            nn.Linear(256, proj_dim)
        )

    def forward(self, x):
        features = self.encoder(x)
        logits = self.classifier(features)
        proj = F.normalize(self.projector(features), dim=1)
        return logits, proj


# ==========================================
# 4. Multi-Task Loss & Training Loop
# ==========================================
def style_invariance_loss(z_clean, z_stylized, temperature=0.1):
    """InfoNCE loss pulling clean and stylized views of the same resume together."""
    batch_size = z_clean.size(0)
    logits = torch.matmul(z_clean, z_stylized.T) / temperature
    targets = torch.arange(batch_size, device=z_clean.device)
    return F.cross_entropy(logits, targets)


def train_epoch(model, stylizer, dataloader, optimizer, device, lambda_inv=0.25):
    model.train()
    bce_criterion = nn.BCEWithLogitsLoss()
    total_loss, correct_preds, total_labels = 0.0, 0, 0

    for clean_imgs, style_imgs, labels in dataloader:
        clean_imgs = clean_imgs.to(device)
        style_imgs = style_imgs.to(device)
        labels = labels.to(device)

        # Generate stylized version (SIN) on-the-fly
        stylized_imgs = stylizer(clean_imgs, style_imgs)

        # Forward pass on both clean and stylized views (50/50 joint training)
        logits_clean, z_clean = model(clean_imgs)
        logits_stylized, z_stylized = model(stylized_imgs)

        # Classification loss on both clean and stylized resumes
        loss_cls = 0.5 * (
            bce_criterion(logits_clean, labels) +
            bce_criterion(logits_stylized, labels)
        )

        # Style-invariance loss enforcing shape/layout reliance over texture
        loss_inv = style_invariance_loss(z_clean, z_stylized)
        loss = loss_cls + lambda_inv * loss_inv

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        preds = (torch.sigmoid(logits_clean) > 0.5).float()
        correct_preds += (preds == labels).sum().item()
        total_labels += labels.numel()

    return total_loss / len(dataloader), correct_preds / total_labels


# ==========================================
# 5. Inference & Bias Diagnosis Output
# ==========================================
@torch.no_grad()
def predict_resume_bias(model, image_path, device, threshold=0.5):
    model.eval()
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])
    img = transform(Image.open(image_path).convert("RGB")).unsqueeze(0).to(device)
    logits, _ = model(img)
    probs = torch.sigmoid(logits).squeeze(0).cpu().tolist()

    return {
        "selection_bias_prob": round(probs[0], 4),
        "representation_bias_prob": round(probs[1], 4),
        "selection_bias_detected": probs[0] >= threshold,
        "representation_bias_detected": probs[1] >= threshold,
    }


# ==========================================
# Example Execution
# ==========================================
if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Replace with your actual dataset paths
    resume_samples = [
        {"image_path": "data/resumes/title_only_001.png", "labels": [1, 0]},  # Selection bias only
        {"image_path": "data/resumes/title_only_002.png", "labels": [0, 1]},  # Representation bias only
        {"image_path": "data/resumes/title_only_003.png", "labels": [1, 1]},  # Both biases
        {"image_path": "data/resumes/title_only_004.png", "labels": [0, 0]},  # Unbiased
    ]
    texture_styles = [
        "data/styles/texture_01.jpg",
        "data/styles/texture_02.jpg",
    ]

    # Instantiate components
    stylizer = AdaINStylizer(alpha=0.7).to(device)
    model = ResumeBiasDetector(num_bias_classes=2).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=1e-2)

    # Note: In production, load pretrained AdaIN decoder weights for clean style transfer.
    # dataset = TitleResumeBiasDataset(resume_samples, texture_styles)
    # loader = DataLoader(dataset, batch_size=16, shuffle=True)
    # for epoch in range(10):
    #     loss, acc = train_epoch(model, stylizer, loader, optimizer, device)
    #     print(f"Epoch {epoch+1:02d} | Loss: {loss:.4f} | Label Acc: {acc:.4f}")

    # Sample output structure
    sample_output = {
        "selection_bias_prob": 0.8721,
        "representation_bias_prob": 0.1430,
        "selection_bias_detected": True,
        "representation_bias_detected": False,
    }
    print("Expected Inference Output:", sample_output)