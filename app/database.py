"""
HealthAI Database Module (SQLite + SQLAlchemy 2.0)
Defines the 8 relational tables with foreign key constraints (PRAGMA foreign_keys = ON),
PBKDF2-HMAC-SHA256 password hashing, and initial seed data.
"""

from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from datetime import datetime, timezone
from pathlib import Path
from typing import Generator

from sqlalchemy import (
    Boolean,
    CheckConstraint,
    Column,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    event,
    select,
)
from sqlalchemy.orm import DeclarativeBase, Session, relationship, sessionmaker

BASE_DIR = Path(__file__).resolve().parent.parent
DB_PATH = BASE_DIR / "healthai.db"
DATABASE_URL = f"sqlite:///{DB_PATH.as_posix()}"

PBKDF2_ITERATIONS = 120_000


def hash_password(password: str) -> str:
    """Hash a plaintext password using PBKDF2-HMAC-SHA256 with a random 16-byte salt."""
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        bytes.fromhex(salt),
        PBKDF2_ITERATIONS,
    )
    return f"pbkdf2_sha256${PBKDF2_ITERATIONS}${salt}${dk.hex()}"


def verify_password(password: str, password_hash: str) -> bool:
    """Verify a plaintext password against a stored PBKDF2-HMAC-SHA256 hash."""
    try:
        scheme, iter_str, salt_hex, expected_hex = password_hash.split("$", 3)
        if scheme != "pbkdf2_sha256":
            return False
        iterations = int(iter_str)
        dk = hashlib.pbkdf2_hmac(
            "sha256",
            password.encode("utf-8"),
            bytes.fromhex(salt_hex),
            iterations,
        )
        return hmac.compare_digest(dk.hex(), expected_hex)
    except (ValueError, TypeError):
        return False


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False},
    echo=False,
    future=True,
)


@event.listens_for(engine, "connect")
def _set_sqlite_pragma(dbapi_connection, _connection_record) -> None:
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys = ON;")
    cursor.close()


SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, future=True)


class Base(DeclarativeBase):
    pass


class User(Base):
    __tablename__ = "Users"
    __table_args__ = (
        CheckConstraint("Role IN ('User', 'Admin')", name="ck_users_role"),
    )

    UserID = Column(Integer, primary_key=True, autoincrement=True)
    FullName = Column(String(120), nullable=False)
    Email = Column(String(160), unique=True, nullable=False, index=True)
    PasswordHash = Column(String(256), nullable=False)
    Role = Column(String(20), nullable=False, default="User")
    Status = Column(String(20), nullable=False, default="Active")
    CreatedAt = Column(String(32), nullable=False, default=utc_now_iso)

    health_profile = relationship(
        "HealthProfile",
        back_populates="user",
        uselist=False,
        cascade="all, delete-orphan",
    )


class HealthProfile(Base):
    __tablename__ = "HealthProfiles"

    ProfileID = Column(Integer, primary_key=True, autoincrement=True)
    UserID = Column(
        Integer,
        ForeignKey("Users.UserID", ondelete="CASCADE"),
        unique=True,
        nullable=False,
    )
    PatientCode = Column(String(32), unique=True, nullable=False)
    DateOfBirth = Column(String(16), nullable=False)
    Gender = Column(String(16), nullable=False)
    BloodType = Column(String(8), nullable=True)
    HeightCm = Column(Float, nullable=True)
    WeightKg = Column(Float, nullable=True)
    FamilyHistoryDiabetes = Column(Boolean, nullable=False, default=False)
    FamilyHistoryCardio = Column(Boolean, nullable=False, default=False)
    PersonalMedicalHistory = Column(Text, nullable=True)
    Allergies = Column(Text, nullable=True)
    SmokingStatus = Column(String(32), nullable=False, default="Never")
    AlcoholConsumption = Column(String(32), nullable=False, default="None")
    PhysicalActivityLevel = Column(String(32), nullable=False, default="Moderate")
    SleepHoursPerDay = Column(Float, nullable=False, default=7.0)
    UpdatedAt = Column(String(32), nullable=False, default=utc_now_iso)

    user = relationship("User", back_populates="health_profile")
    assessments = relationship(
        "Assessment",
        back_populates="profile",
        cascade="all, delete-orphan",
    )


class MedicalIndicator(Base):
    __tablename__ = "MedicalIndicators"

    IndicatorID = Column(Integer, primary_key=True, autoincrement=True)
    IndicatorCode = Column(String(32), unique=True, nullable=False, index=True)
    IndicatorName = Column(String(120), nullable=False)
    Category = Column(String(64), nullable=False)
    Unit = Column(String(32), nullable=False)
    NormalMin = Column(Float, nullable=False)
    NormalMax = Column(Float, nullable=False)
    ValidMin = Column(Float, nullable=False)
    ValidMax = Column(Float, nullable=False)
    Description = Column(Text, nullable=True)


class MLModel(Base):
    __tablename__ = "MLModels"

    ModelID = Column(Integer, primary_key=True, autoincrement=True)
    ModelName = Column(String(120), nullable=False)
    DiseaseType = Column(String(64), nullable=False, index=True)
    AlgorithmName = Column(String(120), nullable=False)
    Version = Column(String(32), nullable=False)
    FilePath = Column(String(256), nullable=False)
    Accuracy = Column(Float, nullable=True)
    PrecisionScore = Column(Float, nullable=True)
    RecallScore = Column(Float, nullable=True)
    F1Score = Column(Float, nullable=True)
    F2Score = Column(Float, nullable=True)
    PrAuc = Column(Float, nullable=True)
    BrierScore = Column(Float, nullable=True)
    ThresholdLow = Column(Float, nullable=False, default=0.30)
    ThresholdHigh = Column(Float, nullable=False, default=0.65)
    IsActive = Column(Boolean, nullable=False, default=True)
    TrainedDate = Column(String(32), nullable=False, default=utc_now_iso)


class Assessment(Base):
    __tablename__ = "Assessments"

    AssessmentID = Column(Integer, primary_key=True, autoincrement=True)
    AssessmentCode = Column(String(32), unique=True, nullable=False)
    ProfileID = Column(
        Integer,
        ForeignKey("HealthProfiles.ProfileID", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    AssessmentDate = Column(String(32), nullable=False)
    CurrentHeightCm = Column(Float, nullable=True)
    CurrentWeightKg = Column(Float, nullable=True)
    CalculatedBMI = Column(Float, nullable=True)
    Status = Column(String(32), nullable=False, default="Completed")
    Notes = Column(Text, nullable=True)

    profile = relationship("HealthProfile", back_populates="assessments")
    metrics = relationship(
        "AssessmentMetric",
        back_populates="assessment",
        cascade="all, delete-orphan",
    )
    predictions = relationship(
        "PredictionResult",
        back_populates="assessment",
        cascade="all, delete-orphan",
    )


class AssessmentMetric(Base):
    __tablename__ = "AssessmentMetrics"

    MetricID = Column(Integer, primary_key=True, autoincrement=True)
    AssessmentID = Column(
        Integer,
        ForeignKey("Assessments.AssessmentID", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    IndicatorID = Column(
        Integer,
        ForeignKey("MedicalIndicators.IndicatorID", ondelete="RESTRICT"),
        nullable=False,
    )
    MetricValue = Column(Float, nullable=False)
    EvaluationStatus = Column(String(32), nullable=False)

    assessment = relationship("Assessment", back_populates="metrics")
    indicator = relationship("MedicalIndicator")


class PredictionResult(Base):
    __tablename__ = "PredictionResults"

    ResultID = Column(Integer, primary_key=True, autoincrement=True)
    AssessmentID = Column(
        Integer,
        ForeignKey("Assessments.AssessmentID", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    ModelID = Column(
        Integer,
        ForeignKey("MLModels.ModelID", ondelete="RESTRICT"),
        nullable=False,
    )
    DiseaseType = Column(String(64), nullable=False)
    RiskPercentage = Column(Float, nullable=False)
    RiskMinUncertainty = Column(Float, nullable=False)
    RiskMaxUncertainty = Column(Float, nullable=False)
    RiskLevel = Column(String(32), nullable=False)
    ChangeFromLastMonth = Column(Float, nullable=True)
    MedicalNarration = Column(Text, nullable=True)
    Recommendations = Column(Text, nullable=True)
    DominoInsight = Column(Text, nullable=True)

    assessment = relationship("Assessment", back_populates="predictions")
    model = relationship("MLModel")
    shap_explanations = relationship(
        "ShapExplanation",
        back_populates="prediction",
        cascade="all, delete-orphan",
    )


class ShapExplanation(Base):
    __tablename__ = "ShapExplanations"

    ShapID = Column(Integer, primary_key=True, autoincrement=True)
    ResultID = Column(
        Integer,
        ForeignKey("PredictionResults.ResultID", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    IndicatorID = Column(
        Integer,
        ForeignKey("MedicalIndicators.IndicatorID", ondelete="RESTRICT"),
        nullable=False,
    )
    IndicatorSnapshotValue = Column(Float, nullable=False)
    ShapPercentage = Column(Float, nullable=False)
    ImpactDirection = Column(String(16), nullable=False)

    prediction = relationship("PredictionResult", back_populates="shap_explanations")
    indicator = relationship("MedicalIndicator")


SEED_INDICATORS = [
    {
        "IndicatorCode": "HEIGHT",
        "IndicatorName": "Chiều cao",
        "Category": "Anthropometric",
        "Unit": "cm",
        "NormalMin": 140.0,
        "NormalMax": 200.0,
        "ValidMin": 50.0,
        "ValidMax": 250.0,
        "Description": "Chiều cao cơ thể đo ở tư thế đứng thẳng, dùng để tính chỉ số BMI.",
    },
    {
        "IndicatorCode": "WEIGHT",
        "IndicatorName": "Cân nặng",
        "Category": "Anthropometric",
        "Unit": "kg",
        "NormalMin": 40.0,
        "NormalMax": 90.0,
        "ValidMin": 10.0,
        "ValidMax": 300.0,
        "Description": "Cân nặng cơ thể hiện tại.",
    },
    {
        "IndicatorCode": "BMI",
        "IndicatorName": "Chỉ số khối cơ thể (BMI)",
        "Category": "Anthropometric",
        "Unit": "kg/m²",
        "NormalMin": 18.5,
        "NormalMax": 24.9,
        "ValidMin": 10.0,
        "ValidMax": 65.0,
        "Description": "Đánh giá tình trạng gầy, bình thường, thừa cân hay béo phì (theo chuẩn IDI & WPRO cho người châu Á ngưỡng thừa cân >= 23, chuẩn WHO >= 25).",
    },
    {
        "IndicatorCode": "SYS_BP",
        "IndicatorName": "Huyết áp tâm thu",
        "Category": "Vital Signs",
        "Unit": "mmHg",
        "NormalMin": 90.0,
        "NormalMax": 120.0,
        "ValidMin": 50.0,
        "ValidMax": 260.0,
        "Description": "Áp lực máu tối đa lên thành động mạch khi tim co bóp.",
    },
    {
        "IndicatorCode": "DIA_BP",
        "IndicatorName": "Huyết áp tâm trương",
        "Category": "Vital Signs",
        "Unit": "mmHg",
        "NormalMin": 60.0,
        "NormalMax": 80.0,
        "ValidMin": 30.0,
        "ValidMax": 160.0,
        "Description": "Áp lực máu lên thành động mạch khi tim giãn nghỉ giữa các nhịp đập.",
    },
    {
        "IndicatorCode": "PULSE",
        "IndicatorName": "Nhịp tim lúc nghỉ",
        "Category": "Vital Signs",
        "Unit": "bpm",
        "NormalMin": 60.0,
        "NormalMax": 100.0,
        "ValidMin": 30.0,
        "ValidMax": 220.0,
        "Description": "Số nhịp đập của tim trong một phút ở trạng thái nghỉ ngơi.",
    },
    {
        "IndicatorCode": "GLUCOSE",
        "IndicatorName": "Đường huyết lúc đói",
        "Category": "Metabolic",
        "Unit": "mmol/L",
        "NormalMin": 3.9,
        "NormalMax": 5.6,
        "ValidMin": 1.0,
        "ValidMax": 35.0,
        "Description": "Nồng độ glucose trong huyết tương sau khi nhịn ăn ít nhất 8 giờ.",
    },
    {
        "IndicatorCode": "HBA1C",
        "IndicatorName": "HbA1c",
        "Category": "Metabolic",
        "Unit": "%",
        "NormalMin": 4.0,
        "NormalMax": 5.6,
        "ValidMin": 3.0,
        "ValidMax": 18.0,
        "Description": "Tỷ lệ hemoglobin gắn đường phản ánh mức đường huyết trung bình trong 2-3 tháng qua.",
    },
    {
        "IndicatorCode": "CHOLESTEROL",
        "IndicatorName": "Cholesterol toàn phần",
        "Category": "Lipid",
        "Unit": "mmol/L",
        "NormalMin": 3.0,
        "NormalMax": 5.2,
        "ValidMin": 1.0,
        "ValidMax": 15.0,
        "Description": "Tổng lượng cholesterol lưu hành trong máu, liên quan chặt chẽ đến xơ vữa động mạch.",
    },
    {
        "IndicatorCode": "TRIGLYCERIDE",
        "IndicatorName": "Triglyceride",
        "Category": "Lipid",
        "Unit": "mmol/L",
        "NormalMin": 0.4,
        "NormalMax": 1.7,
        "ValidMin": 0.2,
        "ValidMax": 20.0,
        "Description": "Chỉ số mỡ trung tính trong máu, tăng cao làm tăng nguy cơ tim mạch và kháng insulin.",
    },
    {
        "IndicatorCode": "CREATININ",
        "IndicatorName": "Creatinine huyết thanh",
        "Category": "Renal",
        "Unit": "µmol/L",
        "NormalMin": 53.0,
        "NormalMax": 106.0,
        "ValidMin": 20.0,
        "ValidMax": 1500.0,
        "Description": "Sản phẩm thoái giáng của creatine cơ bắp được thận lọc thải, phản ánh chức năng lọc cầu thận.",
    },
    {
        "IndicatorCode": "ALBUMIN_ACR",
        "IndicatorName": "Tỷ lệ Albumin/Creatinine niệu (ACR)",
        "Category": "Renal",
        "Unit": "mg/g",
        "NormalMin": 0.0,
        "NormalMax": 30.0,
        "ValidMin": 0.0,
        "ValidMax": 3000.0,
        "Description": "Dấu ấn phát hiện sớm tổn thương màng lọc cầu thận (microalbumin niệu khi >= 30 mg/g).",
    },
    {
        "IndicatorCode": "BUN",
        "IndicatorName": "Ure máu (BUN)",
        "Category": "Renal",
        "Unit": "mmol/L",
        "NormalMin": 2.5,
        "NormalMax": 7.5,
        "ValidMin": 0.5,
        "ValidMax": 50.0,
        "Description": "Nồng độ nitơ ure trong máu, hỗ trợ đánh giá chức năng đào thải của thận.",
    },
    {
        "IndicatorCode": "EGFR",
        "IndicatorName": "Mức lọc cầu thận ước tính (eGFR)",
        "Category": "Renal",
        "Unit": "mL/min/1.73m²",
        "NormalMin": 90.0,
        "NormalMax": 130.0,
        "ValidMin": 5.0,
        "ValidMax": 160.0,
        "Description": "Chỉ số vàng đánh giá mức độ suy giảm chức năng thận mạn (CKD khi eGFR < 60 kéo dài).",
    },
]


def evaluate_metric_status(value: float, indicator: MedicalIndicator) -> str:
    """Classify a numeric measurement against indicator normal thresholds."""
    if indicator.IndicatorCode == "EGFR":
        if value < 60.0:
            return "Critical"
        if value < indicator.NormalMin:
            return "Low"
        return "Normal"
    if value < indicator.NormalMin:
        return "Low"
    if value > indicator.NormalMax * 1.25:
        return "Critical"
    if value > indicator.NormalMax:
        return "High"
    return "Normal"


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def init_db() -> None:
    """Create all 8 tables in SQLite with foreign key enforcement."""
    Base.metadata.create_all(bind=engine)


def seed_database() -> None:
    """Idempotently seed indicators, demo accounts, 6-month history, and baseline model rows."""
    init_db()
    with SessionLocal() as db:
        # 1. Seed MedicalIndicators
        existing_codes = {
            row[0] for row in db.execute(select(MedicalIndicator.IndicatorCode)).all()
        }
        for item in SEED_INDICATORS:
            if item["IndicatorCode"] not in existing_codes:
                db.add(MedicalIndicator(**item))
        db.flush()

        indicators_by_code = {
            ind.IndicatorCode: ind
            for ind in db.execute(select(MedicalIndicator)).scalars().all()
        }

        # 2. Seed Admin & Demo User accounts
        admin_user = db.execute(
            select(User).where(User.Email == "admin@healthai.vn")
        ).scalar_one_or_none()
        if admin_user is None:
            admin_user = User(
                FullName="Quản trị viên Hệ thống",
                Email="admin@healthai.vn",
                PasswordHash=hash_password("admin123"),
                Role="Admin",
                Status="Active",
                CreatedAt="2026-01-10T08:00:00Z",
            )
            db.add(admin_user)

        demo_user = db.execute(
            select(User).where(User.Email == "dat.nguyen@healthai.vn")
        ).scalar_one_or_none()
        if demo_user is None:
            demo_user = User(
                FullName="Nguyễn Thành Đạt",
                Email="dat.nguyen@healthai.vn",
                PasswordHash=hash_password("123456"),
                Role="User",
                Status="Active",
                CreatedAt="2026-06-15T09:00:00Z",
            )
            db.add(demo_user)
            db.flush()

        # 3. Seed Demo User HealthProfile
        profile = db.execute(
            select(HealthProfile).where(HealthProfile.UserID == demo_user.UserID)
        ).scalar_one_or_none()
        if profile is None:
            profile = HealthProfile(
                UserID=demo_user.UserID,
                PatientCode="BN-2026-0001",
                DateOfBirth="1981-05-14",
                Gender="Male",
                BloodType="O+",
                HeightCm=171.0,
                WeightKg=78.5,
                FamilyHistoryDiabetes=True,
                FamilyHistoryCardio=True,
                PersonalMedicalHistory="Rối loạn lipid máu nhẹ, tiền tăng huyết áp theo dõi định kỳ.",
                Allergies="Không ghi nhận dị ứng thuốc.",
                SmokingStatus="Former",
                AlcoholConsumption="Moderate",
                PhysicalActivityLevel="Moderate",
                SleepHoursPerDay=6.5,
                UpdatedAt="2026-12-10T08:30:00Z",
            )
            db.add(profile)
            db.flush()

        # 4. Seed placeholder MLModels if none exist yet (train_models.py updates with real metrics)
        models_by_disease = {
            m.DiseaseType: m
            for m in db.execute(select(MLModel).where(MLModel.IsActive == True)).scalars().all()
        }
        default_models_spec = [
            (
                "CardioGuard XGBoost v1.0",
                "Cardiovascular",
                "XGBoost + Isotonic/Sigmoid Calibration",
                "1.0.0",
                "artifacts/cardiovascular_model.joblib",
                0.28,
                0.62,
            ),
            (
                "DiabeSense LightGBM v1.0",
                "Diabetes",
                "LightGBM + CalibratedClassifierCV",
                "1.0.0",
                "artifacts/diabetes_model.joblib",
                0.30,
                0.65,
            ),
            (
                "RenalShield RandomForest v1.0",
                "CKD",
                "RandomForest + CalibratedClassifierCV",
                "1.0.0",
                "artifacts/ckd_model.joblib",
                0.25,
                0.60,
            ),
        ]
        for m_name, d_type, alg, ver, fpath, t_low, t_high in default_models_spec:
            if d_type not in models_by_disease:
                model_row = MLModel(
                    ModelName=m_name,
                    DiseaseType=d_type,
                    AlgorithmName=alg,
                    Version=ver,
                    FilePath=fpath,
                    ThresholdLow=t_low,
                    ThresholdHigh=t_high,
                    IsActive=True,
                    TrainedDate=utc_now_iso(),
                )
                db.add(model_row)
                db.flush()
                models_by_disease[d_type] = model_row

        # 5. Seed 6-month history (T7/2026 - T12/2026) for demo user
        existing_assessments = db.execute(
            select(Assessment).where(Assessment.ProfileID == profile.ProfileID)
        ).scalars().all()

        if not existing_assessments:
            monthly_snapshots = [
                {
                    "code": "AS-202607-001",
                    "date": "2026-07-15T08:30:00Z",
                    "notes": "Khám định kỳ tháng 7/2026 - bắt đầu theo dõi nguy cơ chuyển hóa.",
                    "values": {
                        "HEIGHT": 171.0,
                        "WEIGHT": 79.0,
                        "SYS_BP": 132.0,
                        "DIA_BP": 84.0,
                        "PULSE": 76.0,
                        "GLUCOSE": 5.9,
                        "HBA1C": 5.8,
                        "CHOLESTEROL": 5.4,
                        "TRIGLYCERIDE": 1.9,
                        "CREATININ": 92.0,
                        "ALBUMIN_ACR": 18.0,
                        "BUN": 5.8,
                        "EGFR": 88.0,
                    },
                    "risks": {
                        "Cardiovascular": (41.2, 38.0, 44.5, "Medium", None),
                        "Diabetes": (44.8, 41.5, 48.0, "Medium", None),
                        "CKD": (22.4, 19.5, 25.0, "Low", None),
                    },
                },
                {
                    "code": "AS-202608-002",
                    "date": "2026-08-14T09:00:00Z",
                    "notes": "Khám định kỳ tháng 8/2026 - công việc căng thẳng, ít vận động.",
                    "values": {
                        "HEIGHT": 171.0,
                        "WEIGHT": 80.2,
                        "SYS_BP": 136.0,
                        "DIA_BP": 86.0,
                        "PULSE": 79.0,
                        "GLUCOSE": 6.2,
                        "HBA1C": 6.0,
                        "CHOLESTEROL": 5.7,
                        "TRIGLYCERIDE": 2.1,
                        "CREATININ": 96.0,
                        "ALBUMIN_ACR": 24.0,
                        "BUN": 6.1,
                        "EGFR": 84.5,
                    },
                    "risks": {
                        "Cardiovascular": (48.5, 45.0, 52.0, "Medium", 7.3),
                        "Diabetes": (52.1, 48.5, 55.8, "Medium", 7.3),
                        "CKD": (27.8, 24.6, 31.0, "Medium", 5.4),
                    },
                },
                {
                    "code": "AS-202609-003",
                    "date": "2026-09-16T08:45:00Z",
                    "notes": "Khám định kỳ tháng 9/2026 - đường huyết đói và huyết áp tăng nhẹ.",
                    "values": {
                        "HEIGHT": 171.0,
                        "WEIGHT": 81.0,
                        "SYS_BP": 140.0,
                        "DIA_BP": 89.0,
                        "PULSE": 82.0,
                        "GLUCOSE": 6.6,
                        "HBA1C": 6.3,
                        "CHOLESTEROL": 6.0,
                        "TRIGLYCERIDE": 2.4,
                        "CREATININ": 102.0,
                        "ALBUMIN_ACR": 32.0,
                        "BUN": 6.5,
                        "EGFR": 79.0,
                    },
                    "risks": {
                        "Cardiovascular": (57.4, 54.0, 61.0, "Medium", 8.9),
                        "Diabetes": (61.8, 58.2, 65.4, "Medium", 9.7),
                        "CKD": (35.2, 31.8, 38.5, "Medium", 7.4),
                    },
                },
                {
                    "code": "AS-202610-004",
                    "date": "2026-10-15T08:20:00Z",
                    "notes": "Khám định kỳ tháng 10/2026 - đạt đỉnh nguy cơ, bắt đầu điều chỉnh chế độ ăn và đi bộ 30 phút/ngày.",
                    "values": {
                        "HEIGHT": 171.0,
                        "WEIGHT": 81.4,
                        "SYS_BP": 142.0,
                        "DIA_BP": 90.0,
                        "PULSE": 83.0,
                        "GLUCOSE": 6.8,
                        "HBA1C": 6.4,
                        "CHOLESTEROL": 6.1,
                        "TRIGLYCERIDE": 2.5,
                        "CREATININ": 105.0,
                        "ALBUMIN_ACR": 36.0,
                        "BUN": 6.8,
                        "EGFR": 76.0,
                    },
                    "risks": {
                        "Cardiovascular": (63.5, 60.0, 67.2, "High", 6.1),
                        "Diabetes": (66.4, 63.0, 70.1, "High", 4.6),
                        "CKD": (39.6, 36.0, 43.2, "Medium", 4.4),
                    },
                },
                {
                    "code": "AS-202611-005",
                    "date": "2026-11-14T08:15:00Z",
                    "notes": "Khám định kỳ tháng 11/2026 - đáp ứng tốt với thay đổi lối sống, giảm tinh bột và muối.",
                    "values": {
                        "HEIGHT": 171.0,
                        "WEIGHT": 79.8,
                        "SYS_BP": 135.0,
                        "DIA_BP": 85.0,
                        "PULSE": 77.0,
                        "GLUCOSE": 6.2,
                        "HBA1C": 6.1,
                        "CHOLESTEROL": 5.6,
                        "TRIGLYCERIDE": 2.0,
                        "CREATININ": 98.0,
                        "ALBUMIN_ACR": 27.0,
                        "BUN": 6.2,
                        "EGFR": 82.0,
                    },
                    "risks": {
                        "Cardiovascular": (51.0, 47.5, 54.5, "Medium", -12.5),
                        "Diabetes": (54.2, 50.8, 57.6, "Medium", -12.2),
                        "CKD": (30.1, 26.8, 33.4, "Medium", -9.5),
                    },
                },
                {
                    "code": "AS-202612-006",
                    "date": "2026-12-10T08:30:00Z",
                    "notes": "Khám định kỳ tháng 12/2026 - xu hướng cải thiện rõ rệt trên cả 3 nhóm nguy cơ.",
                    "values": {
                        "HEIGHT": 171.0,
                        "WEIGHT": 78.5,
                        "SYS_BP": 130.0,
                        "DIA_BP": 82.0,
                        "PULSE": 74.0,
                        "GLUCOSE": 5.9,
                        "HBA1C": 5.9,
                        "CHOLESTEROL": 5.3,
                        "TRIGLYCERIDE": 1.8,
                        "CREATININ": 93.0,
                        "ALBUMIN_ACR": 21.0,
                        "BUN": 5.7,
                        "EGFR": 87.0,
                    },
                    "risks": {
                        "Cardiovascular": (42.8, 39.4, 46.1, "Medium", -8.2),
                        "Diabetes": (46.5, 43.1, 49.8, "Medium", -7.7),
                        "CKD": (24.3, 21.0, 27.6, "Low", -5.8),
                    },
                },
            ]

            for snap in monthly_snapshots:
                vals = dict(snap["values"])
                h_m = vals["HEIGHT"] / 100.0
                bmi = round(vals["WEIGHT"] / (h_m * h_m), 2)
                vals["BMI"] = bmi

                assessment = Assessment(
                    AssessmentCode=snap["code"],
                    ProfileID=profile.ProfileID,
                    AssessmentDate=snap["date"],
                    CurrentHeightCm=vals["HEIGHT"],
                    CurrentWeightKg=vals["WEIGHT"],
                    CalculatedBMI=bmi,
                    Status="Completed",
                    Notes=snap["notes"],
                )
                db.add(assessment)
                db.flush()

                for code, m_val in vals.items():
                    ind = indicators_by_code[code]
                    db.add(
                        AssessmentMetric(
                            AssessmentID=assessment.AssessmentID,
                            IndicatorID=ind.IndicatorID,
                            MetricValue=m_val,
                            EvaluationStatus=evaluate_metric_status(m_val, ind),
                        )
                    )

                domino_payload = {
                    "axis": "Cardio-Renal-Metabolic (CRM)",
                    "summary": (
                        "Huyết áp tâm thu và đường huyết tạo áp lực hiệp đồng lên vi mạch cầu thận; "
                        "khi kiểm soát tốt cân nặng và huyết áp, cả 3 nguy cơ giảm đồng thời."
                    ),
                    "links": [
                        {
                            "from": "Diabetes",
                            "to": "CKD",
                            "driver": "HbA1c & Glucose",
                            "strength": "Moderate" if vals["HBA1C"] >= 6.0 else "Low",
                        },
                        {
                            "from": "Cardiovascular",
                            "to": "CKD",
                            "driver": "SYS_BP",
                            "strength": "Moderate" if vals["SYS_BP"] >= 135 else "Low",
                        },
                    ],
                }

                shap_templates = {
                    "Cardiovascular": [
                        ("SYS_BP", 32.5, "Increase" if vals["SYS_BP"] > 125 else "Decrease"),
                        ("CHOLESTEROL", 24.0, "Increase" if vals["CHOLESTEROL"] > 5.2 else "Decrease"),
                        ("BMI", 18.5, "Increase" if bmi >= 25.0 else "Decrease"),
                        ("TRIGLYCERIDE", 14.0, "Increase" if vals["TRIGLYCERIDE"] > 1.7 else "Decrease"),
                    ],
                    "Diabetes": [
                        ("HBA1C", 36.0, "Increase" if vals["HBA1C"] >= 5.7 else "Decrease"),
                        ("GLUCOSE", 28.0, "Increase" if vals["GLUCOSE"] >= 5.6 else "Decrease"),
                        ("BMI", 20.0, "Increase" if bmi >= 25.0 else "Decrease"),
                        ("TRIGLYCERIDE", 16.0, "Increase" if vals["TRIGLYCERIDE"] > 1.7 else "Decrease"),
                    ],
                    "CKD": [
                        ("EGFR", 38.0, "Increase" if vals["EGFR"] < 90 else "Decrease"),
                        ("ALBUMIN_ACR", 25.0, "Increase" if vals["ALBUMIN_ACR"] >= 30 else "Decrease"),
                        ("CREATININ", 21.0, "Increase" if vals["CREATININ"] > 100 else "Decrease"),
                        ("SYS_BP", 16.0, "Increase" if vals["SYS_BP"] >= 135 else "Decrease"),
                    ],
                }

                for d_type, (risk_pct, r_min, r_max, r_lvl, delta) in snap["risks"].items():
                    model_row = models_by_disease[d_type]
                    pred = PredictionResult(
                        AssessmentID=assessment.AssessmentID,
                        ModelID=model_row.ModelID,
                        DiseaseType=d_type,
                        RiskPercentage=risk_pct,
                        RiskMinUncertainty=r_min,
                        RiskMaxUncertainty=r_max,
                        RiskLevel=r_lvl,
                        ChangeFromLastMonth=delta,
                        MedicalNarration=(
                            f"Đánh giá nguy cơ {d_type} ở mức {r_lvl} ({risk_pct:.1f}%, "
                            f"khoảng tin cậy [{r_min:.1f}% - {r_max:.1f}%])."
                        ),
                        Recommendations=json.dumps(
                            [
                                "Duy trì đi bộ nhanh hoặc tập aerobic tối thiểu 150 phút/tuần.",
                                "Giảm muối (<5g/ngày) và hạn chế đường tinh luyện.",
                                "Tái khám xét nghiệm định kỳ sau 1-3 tháng để theo dõi diễn tiến.",
                            ],
                            ensure_ascii=False,
                        ),
                        DominoInsight=json.dumps(domino_payload, ensure_ascii=False),
                    )
                    db.add(pred)
                    db.flush()

                    for ind_code, shap_pct, direction in shap_templates[d_type]:
                        ind = indicators_by_code[ind_code]
                        db.add(
                            ShapExplanation(
                                ResultID=pred.ResultID,
                                IndicatorID=ind.IndicatorID,
                                IndicatorSnapshotValue=vals[ind_code],
                                ShapPercentage=shap_pct,
                                ImpactDirection=direction,
                            )
                        )

        db.commit()


if __name__ == "__main__":
    seed_database()
    print(f"Database initialized and seeded successfully at: {DB_PATH}")
