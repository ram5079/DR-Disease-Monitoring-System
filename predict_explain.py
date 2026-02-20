import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import cv2
import matplotlib.pyplot as plt
from torchvision import transforms
from torchvision.models import efficientnet_b0
from PIL import Image
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib.pagesizes import A4
from reportlab.lib import colors
from reportlab.platypus import Table, TableStyle
from datetime import datetime
import os

# ==========================
# CONFIG
# ==========================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NUM_CLASSES = 3

IMAGE_PATH = r"C:\Users\navadeepram\Documents\minpi\data\processed\test\No_DR\0709652336e2.png"

CLASS_NAMES = ["Advanced_DR", "Early_DR", "No_DR"]

# ==========================
# LOAD MODEL
# ==========================
model = efficientnet_b0(weights=None)
in_features = model.classifier[1].in_features
model.classifier[1] = nn.Linear(in_features, NUM_CLASSES)

model.load_state_dict(torch.load("best_model.pth", map_location=DEVICE))
model = model.to(DEVICE)
model.eval()

# ==========================
# GRAD-CAM HOOKS
# ==========================
gradients = None
activations = None

def forward_hook(module, input, output):
    global activations
    activations = output

def backward_hook(module, grad_input, grad_output):
    global gradients
    gradients = grad_output[0]

target_layer = model.features[-1]
target_layer.register_forward_hook(forward_hook)
target_layer.register_full_backward_hook(backward_hook)

# ==========================
# PREPROCESS IMAGE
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
# PREDICTION
# ==========================
output = model(input_tensor)
probabilities = F.softmax(output, dim=1)

confidence, pred_class = torch.max(probabilities, dim=1)
pred_class = pred_class.item()
confidence = confidence.item()

all_probs = probabilities.squeeze().cpu().detach().numpy()

# ==========================
# GRAD-CAM
# ==========================
model.zero_grad()
output[0, pred_class].backward()

pooled_gradients = torch.mean(gradients, dim=[0, 2, 3])

for i in range(activations.shape[1]):
    activations[:, i, :, :] *= pooled_gradients[i]

heatmap = torch.mean(activations, dim=1).squeeze()
heatmap = F.relu(heatmap)
heatmap /= torch.max(heatmap)
heatmap = heatmap.cpu().detach().numpy()

original_img = cv2.imread(IMAGE_PATH)
original_img = cv2.resize(original_img, (224, 224))

heatmap_resized = cv2.resize(heatmap, (224, 224))
heatmap_uint8 = np.uint8(255 * heatmap_resized)
heatmap_color = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)

superimposed_img = cv2.addWeighted(original_img, 0.6, heatmap_color, 0.4, 0)

# Save images
original_save = "original_image.jpg"
gradcam_save = "gradcam_image.jpg"

cv2.imwrite(original_save, original_img)
cv2.imwrite(gradcam_save, superimposed_img)

# ==========================
# DETAILED EXPLANATION
# ==========================
if pred_class == 0:
    explanation = f"""
Clinical Interpretation:

The model predicts Advanced Diabetic Retinopathy with {confidence:.2f} confidence.

Grad-CAM visualization shows strong activation in high-intensity retinal regions.
These regions correspond to dense hemorrhagic clusters and exudate-like formations.

The spatial concentration and intensity of lesions indicate severe retinal
microvascular damage consistent with advanced-stage DR.

Risk Level: HIGH
Recommendation: Immediate ophthalmic consultation is advised.
"""

elif pred_class == 1:
    explanation = f"""
Clinical Interpretation:

The model predicts Early Diabetic Retinopathy with {confidence:.2f} confidence.

Grad-CAM highlights moderate activation in localized retinal regions,
suggesting presence of microaneurysms or mild lesion formation.

Retinal vascular structure remains partially preserved,
indicating early pathological progression.

Risk Level: MODERATE
Recommendation: Regular monitoring and glycemic control recommended.
"""

else:
    explanation = f"""
Clinical Interpretation:

The model predicts No Diabetic Retinopathy with {confidence:.2f} confidence.

Activation is primarily concentrated around normal retinal structures
such as the optic disc and vascular network.

No strong lesion clusters or hemorrhagic patterns were detected.

Risk Level: LOW
Recommendation: Routine annual retinal screening advised.
"""
# ==========================
# GENERATE PDF REPORT
# ==========================
report_name = "DR_Report_" + datetime.now().strftime("%Y%m%d_%H%M%S") + ".pdf"
doc = SimpleDocTemplate(report_name, pagesize=A4)
elements = []
styles = getSampleStyleSheet()

elements.append(Paragraph("<b>Diabetic Retinopathy Analysis Report</b>", styles["Heading1"]))
elements.append(Spacer(1, 0.3 * inch))

elements.append(Paragraph(f"<b>Date:</b> {datetime.now()}", styles["Normal"]))
elements.append(Spacer(1, 0.2 * inch))

elements.append(Paragraph(f"<b>Predicted Class:</b> {CLASS_NAMES[pred_class]}", styles["Normal"]))
elements.append(Paragraph(f"<b>Confidence:</b> {confidence:.2f}", styles["Normal"]))
elements.append(Spacer(1, 0.2 * inch))

# Probability Table
data = [
    ["Class", "Probability"],
]

for i in range(NUM_CLASSES):
    data.append([CLASS_NAMES[i], f"{all_probs[i]:.2f}"])

table = Table(data, colWidths=[2 * inch, 2 * inch])
table.setStyle(TableStyle([
    ('BACKGROUND', (0,0), (-1,0), colors.lightgrey),
    ('GRID', (0,0), (-1,-1), 1, colors.black),
]))
elements.append(table)
elements.append(Spacer(1, 0.3 * inch))

elements.append(Paragraph("<b>Model Explanation:</b>", styles["Heading2"]))
elements.append(Spacer(1, 0.1 * inch))
elements.append(Paragraph(explanation, styles["Normal"]))
elements.append(Spacer(1, 0.3 * inch))

elements.append(Paragraph("<b>Original Retinal Image:</b>", styles["Heading3"]))
elements.append(Spacer(1, 0.1 * inch))
elements.append(RLImage(original_save, width=4*inch, height=4*inch))
elements.append(Spacer(1, 0.3 * inch))

elements.append(Paragraph("<b>Grad-CAM Visualization:</b>", styles["Heading3"]))
elements.append(Spacer(1, 0.1 * inch))
elements.append(RLImage(gradcam_save, width=4*inch, height=4*inch))

doc.build(elements)

print("\nReport generated successfully:", report_name)