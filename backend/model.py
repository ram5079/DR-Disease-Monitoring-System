# backend/model.py

import os
from datetime import datetime
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
from torchvision import transforms
from torchvision.models import efficientnet_b0
from PIL import Image

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 3
CLASS_NAMES = ["Advanced_DR", "Early_DR", "No_DR"]

# ==========================
# LOAD MODEL ONCE
# ==========================

model = efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_PATH = os.path.join(BASE_DIR, "best_model.pth")

if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(f"Model file not found at {MODEL_PATH}")

model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
model.to(DEVICE)
model.eval()


# ==========================
# PREDICT + GRADCAM
# ==========================

def predict_and_analyze(image_path):

    gradients = None
    activations = None

    def forward_hook(module, input, output):
        nonlocal activations
        activations = output

    def backward_hook(module, grad_input, grad_output):
        nonlocal gradients
        gradients = grad_output[0]

    target_layer = model.features[-1]
    handle_forward = target_layer.register_forward_hook(forward_hook)
    handle_backward = target_layer.register_full_backward_hook(backward_hook)

    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert("RGB")
    input_tensor = transform(image).unsqueeze(0).to(DEVICE)

    output = model(input_tensor)
    probs = F.softmax(output, dim=1)

    confidence, pred_class = torch.max(probs, dim=1)
    pred_class = pred_class.item()
    confidence = confidence.item()

    # Backprop for GradCAM
    model.zero_grad()
    output[0, pred_class].backward()

    pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])

    for i in range(activations.shape[1]):
        activations[:, i, :, :] *= pooled_gradients[i]

    heatmap = torch.mean(activations, dim=1).squeeze()
    heatmap = F.relu(heatmap)

    # Avoid division by zero
    if torch.max(heatmap) != 0:
        heatmap /= torch.max(heatmap)

    heatmap = heatmap.cpu().detach().numpy()

    # ==========================
    # SAVE HEATMAP IMAGE
    # ==========================

    original_img = cv2.imread(image_path)
    original_img = cv2.resize(original_img, (224, 224))

    heatmap_resized = cv2.resize(heatmap, (224, 224))
    heatmap_uint8 = np.uint8(255 * heatmap_resized)
    heatmap_colored = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

    superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap_colored, 0.4, 0)

    HEATMAP_DIR = os.path.join(BASE_DIR, "backend", "uploads", "heatmaps")
    os.makedirs(HEATMAP_DIR, exist_ok=True)

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    heatmap_path = os.path.join(
        HEATMAP_DIR,
        f"heatmap_{timestamp}.jpg"
    )

    cv2.imwrite(heatmap_path, superimposed_img)

    # ==========================
    # METRICS
    # ==========================

    lesion_score = float(np.sum(heatmap))
    high_area = float(np.sum(heatmap > 0.6) / heatmap.size)

    # Remove hooks (important)
    handle_forward.remove()
    handle_backward.remove()

    return {
        "predicted_class": CLASS_NAMES[pred_class],
        "confidence": confidence,
        "probabilities": probs.squeeze().cpu().detach().numpy(),
        "lesion_score": lesion_score,
        "high_area": high_area,
        "heatmap_path": heatmap_path
    }