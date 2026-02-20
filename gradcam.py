import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.models import efficientnet_b0
from PIL import Image
import os
print("GradCAM script started...")

# ==========================
# CONFIG
# ==========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 3

# 👉 CHANGE THIS TO YOUR IMAGE PATH
IMAGE_PATH = r"C:\Users\navadeepram\Documents\minpi\data\processed\test\No_DR\0a85a1e8f9e9.png"

print("Image loaded successfully.")

print("Using device:", DEVICE)

# ==========================
# LOAD MODEL
# ==========================
model = efficientnet_b0(weights=None)

in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

print("Model loaded successfully.")

# ==========================
# HOOKS FOR GRAD-CAM
# ==========================
gradients = None
activations = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

# Use last convolution layer
target_layer = model.features[-1]

target_layer.register_forward_hook(forward_hook)
target_layer.register_backward_hook(backward_hook)

# ==========================
# IMAGE PREPROCESSING
# ==========================
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406],
                         [0.229, 0.224, 0.225])
])

image = Image.open(IMAGE_PATH).convert("RGB")
input_tensor = transform(image).unsqueeze(0).to(DEVICE)

# ==========================
# FORWARD + BACKWARD
# ==========================
output = model(input_tensor)
pred_class = torch.argmax(output, dim=1).item()

model.zero_grad()
output[0, pred_class].backward()

# ==========================
# CREATE HEATMAP
# ==========================
pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])

for i in range(activations.shape[1]):
    activations[:, i, :, :] *= pooled_gradients[i]

heatmap = torch.mean(activations, dim=1).squeeze()
heatmap = F.relu(heatmap)
heatmap /= torch.max(heatmap)
heatmap = heatmap.cpu().detach().numpy()

# ==========================
# OVERLAY HEATMAP
# ==========================
original_img = cv2.imread(IMAGE_PATH)
original_img = cv2.resize(original_img, (224, 224))

heatmap = cv2.resize(heatmap, (224, 224))
heatmap = np.uint8(255 * heatmap)
heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)

superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap, 0.4, 0)

# Save result
output_path = "gradcam_result.jpg"
cv2.imwrite(output_path, superimposed_img)

print("Grad-CAM image saved as:", output_path)

# ==========================
# DISPLAY
# ==========================
plt.figure(figsize=(6,6))
plt.imshow(cv2.cvtColor(superimposed_img, cv2.COLOR_BGR2RGB))
plt.title(f"Predicted Class: {pred_class}")
plt.axis("off")
plt.show()
