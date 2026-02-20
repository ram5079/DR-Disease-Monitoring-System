# backend/main.py

from fastapi import FastAPI, UploadFile, File, Form
import shutil
import os
from datetime import datetime

from database import SessionLocal, PatientScan
from model import predict_and_analyze
from monitoring import compare_scans
from report_generator import generate_monitoring_report

app = FastAPI()

# ==============================
# BASE DIRECTORY
# ==============================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))

IMAGE_UPLOAD_DIR = os.path.join(BASE_DIR, "uploads", "images")
REPORT_UPLOAD_DIR = os.path.join(BASE_DIR, "uploads", "reports")

os.makedirs(IMAGE_UPLOAD_DIR, exist_ok=True)
os.makedirs(REPORT_UPLOAD_DIR, exist_ok=True)


# ==============================
# ROOT ENDPOINT
# ==============================
@app.get("/")
def root():
    return {"message": "DR Monitoring Backend Running"}


# ==============================
# PREDICTION ENDPOINT
# ==============================
@app.post("/predict/")
async def predict(patient_id: str = Form(...), file: UploadFile = File(...)):

    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")

    file_path = os.path.abspath(
        os.path.join(
            IMAGE_UPLOAD_DIR,
            f"{patient_id}_{timestamp}_{file.filename}"
        )
    )

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    result = predict_and_analyze(file_path)

    db = SessionLocal()

    previous = db.query(PatientScan).filter(
        PatientScan.patient_id == patient_id
    ).order_by(PatientScan.scan_date.desc()).first()

    explanation = compare_scans(previous, result)

    # ✅ FIX: Now saving heatmap_path properly
    new_scan = PatientScan(
        patient_id=patient_id,
        predicted_class=result["predicted_class"],
        confidence=result["confidence"],
        prob_advanced=float(result["probabilities"][0]),
        prob_early=float(result["probabilities"][1]),
        prob_no=float(result["probabilities"][2]),
        lesion_score=result["lesion_score"],
        high_activation_area=result["high_area"],
        image_path=file_path,
        heatmap_path=result["heatmap_path"],   # ⭐ THIS WAS MISSING
        pdf_path="Not generated yet"
    )

    db.add(new_scan)
    db.commit()
    db.close()

    return {
        "prediction": result["predicted_class"],
        "confidence": result["confidence"],
        "progression_analysis": explanation,
        "image_saved_at": file_path
    }


# ==============================
# GENERATE MONITORING REPORT
# ==============================
@app.get("/generate_report/{patient_id}")
def generate_report(patient_id: str):

    db = SessionLocal()

    scans = db.query(PatientScan).filter(
        PatientScan.patient_id == patient_id
    ).order_by(PatientScan.scan_date.desc()).all()

    if not scans:
        db.close()
        return {"error": "No scans found for this patient."}

    current = scans[0]
    previous = scans[1] if len(scans) > 1 else None

    report_path = generate_monitoring_report(
        patient_id,
        previous,
        current
    )

    current.pdf_path = report_path
    db.commit()
    db.close()

    return {
        "message": "Monitoring report generated successfully.",
        "report_path": report_path
    }