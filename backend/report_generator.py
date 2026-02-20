# backend/report_generator.py

import os
from datetime import datetime
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Image as RLImage,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.lib import colors


def generate_monitoring_report(patient_id, previous, current):

    # Absolute backend path
    BASE_DIR = os.path.dirname(os.path.abspath(__file__))

    REPORT_DIR = os.path.join(BASE_DIR, "uploads", "reports")
    os.makedirs(REPORT_DIR, exist_ok=True)

    report_name = f"{patient_id}_monitoring_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}.pdf"
    report_path = os.path.join(REPORT_DIR, report_name)

    doc = SimpleDocTemplate(report_path)
    elements = []
    styles = getSampleStyleSheet()

    # =========================
    # TITLE
    # =========================
    elements.append(
        Paragraph("<b>Diabetic Retinopathy Monitoring Report</b>", styles["Heading1"])
    )
    elements.append(Spacer(1, 0.3 * inch))

    elements.append(
        Paragraph(f"<b>Patient ID:</b> {patient_id}", styles["Normal"])
    )
    elements.append(Spacer(1, 0.3 * inch))

    # =========================
    # CURRENT SCAN SUMMARY
    # =========================
    elements.append(Paragraph("<b>Current Scan Summary</b>", styles["Heading2"]))
    elements.append(Spacer(1, 0.2 * inch))

    if current.predicted_class == "Advanced_DR":
        risk_level = "High Risk"
    elif current.predicted_class == "Early_DR":
        risk_level = "Moderate Risk"
    else:
        risk_level = "Low Risk"

    current_data = [
        ["Prediction", current.predicted_class],
        ["Confidence", f"{current.confidence:.2f}"],
        ["Risk Level", risk_level],
        ["Lesion Score", f"{current.lesion_score:.4f}"],
        ["High Activation Area", f"{current.high_activation_area:.6f}"],
    ]

    current_table = Table(current_data, colWidths=[2.5 * inch, 2.5 * inch])
    current_table.setStyle(TableStyle([
        ('GRID', (0, 0), (-1, -1), 1, colors.black),
        ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
    ]))

    elements.append(current_table)
    elements.append(Spacer(1, 0.4 * inch))

    # =========================
    # CURRENT IMAGES
    # =========================
    elements.append(Paragraph("<b>Current Scan Visualization</b>", styles["Heading3"]))
    elements.append(Spacer(1, 0.2 * inch))

    image_row = []

    # Original Image
    if current.image_path and os.path.exists(current.image_path):
        image_row.append(
            RLImage(current.image_path, width=2.8 * inch, height=2.8 * inch)
        )

    # Heatmap Image
    if current.heatmap_path and os.path.exists(current.heatmap_path):
        image_row.append(
            RLImage(current.heatmap_path, width=2.8 * inch, height=2.8 * inch)
        )

    if image_row:
        image_table = Table([image_row])
        elements.append(image_table)
        elements.append(Spacer(1, 0.4 * inch))

    # =========================
    # PREVIOUS SCAN SECTION
    # =========================
    if previous:

        elements.append(Paragraph("<b>Previous Scan Summary</b>", styles["Heading2"]))
        elements.append(Spacer(1, 0.2 * inch))

        previous_data = [
            ["Prediction", previous.predicted_class],
            ["Confidence", f"{previous.confidence:.2f}"],
            ["Lesion Score", f"{previous.lesion_score:.4f}"],
        ]

        prev_table = Table(previous_data, colWidths=[2.5 * inch, 2.5 * inch])
        prev_table.setStyle(TableStyle([
            ('GRID', (0, 0), (-1, -1), 1, colors.black),
            ('BACKGROUND', (0, 0), (-1, 0), colors.lightgrey),
        ]))

        elements.append(prev_table)
        elements.append(Spacer(1, 0.3 * inch))

        # =========================
        # PROGRESSION ANALYSIS
        # =========================
        if previous.lesion_score and previous.lesion_score != 0:
            change = ((current.lesion_score - previous.lesion_score)
                      / previous.lesion_score) * 100
        else:
            change = 0

        elements.append(Paragraph("<b>Progression Analysis</b>", styles["Heading2"]))
        elements.append(Spacer(1, 0.2 * inch))

        if change > 15:
            status = "Significant disease progression detected."
        elif change > 5:
            status = "Mild progression observed."
        elif change < -10:
            status = "Improvement observed compared to previous scan."
        else:
            status = "Disease condition appears stable."

        elements.append(
            Paragraph(
                f"Lesion score changed by {change:.2f}% compared to previous scan.",
                styles["Normal"]
            )
        )
        elements.append(Spacer(1, 0.1 * inch))

        elements.append(Paragraph(status, styles["Normal"]))
        elements.append(Spacer(1, 0.4 * inch))

        # =========================
        # PREVIOUS IMAGES
        # =========================
        if previous.image_path and os.path.exists(previous.image_path):

            elements.append(Paragraph("<b>Previous Scan Visualization</b>", styles["Heading3"]))
            elements.append(Spacer(1, 0.2 * inch))

            prev_image_row = []

            if previous.image_path:
                prev_image_row.append(
                    RLImage(previous.image_path, width=2.8 * inch, height=2.8 * inch)
                )

            if previous.heatmap_path and os.path.exists(previous.heatmap_path):
                prev_image_row.append(
                    RLImage(previous.heatmap_path, width=2.8 * inch, height=2.8 * inch)
                )

            if prev_image_row:
                prev_image_table = Table([prev_image_row])
                elements.append(prev_image_table)
                elements.append(Spacer(1, 0.4 * inch))

    # =========================
    # BUILD PDF
    # =========================
    doc.build(elements)

    return report_path