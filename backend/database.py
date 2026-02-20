# backend/database.py

from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime
from sqlalchemy.orm import declarative_base, sessionmaker
from datetime import datetime

DATABASE_URL = "sqlite:///./dr_monitoring.db"

engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False}
)

SessionLocal = sessionmaker(
    autocommit=False,
    autoflush=False,
    bind=engine
)

Base = declarative_base()


class PatientScan(Base):
    __tablename__ = "patient_scans"

    id = Column(Integer, primary_key=True, index=True)

    # Patient Info
    patient_id = Column(String, index=True)
    scan_date = Column(DateTime, default=datetime.utcnow)

    # Prediction Results
    predicted_class = Column(String)
    confidence = Column(Float)

    # Class Probabilities
    prob_advanced = Column(Float)
    prob_early = Column(Float)
    prob_no = Column(Float)

    # Explainability Metrics
    lesion_score = Column(Float)
    high_activation_area = Column(Float)

    # File Storage Paths
    image_path = Column(String)        # Original uploaded image
    heatmap_path = Column(String)      # GradCAM overlay image  ← NEW
    pdf_path = Column(String)          # Generated monitoring report


# Create tables
Base.metadata.create_all(bind=engine)