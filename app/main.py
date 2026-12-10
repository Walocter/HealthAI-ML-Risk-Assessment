"""
HealthAI FastAPI RESTful Backend & Static SPA Server
Implements:
  - Signed HMAC-SHA256 Bearer Tokens (12-hour expiry) with live DB Status & Role verification
  - Strict IDOR ownership checks (HTTP 403 on cross-user access) & forced Role='User' on public register
  - Clinical assessment pipeline with atomic DB transaction (Assessments, Metrics, Predictions, SHAP)
  - What-If Simulator endpoint with locked profile factors & L1 minimal-effort optimizer
  - Admin Threshold Management with real Validation-set Confusion Matrix & audit log (never touches Test)
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import json
import logging
import os
import secrets
import time
from pathlib import Path
from typing import Any, Dict, List, Literal, Optional, Tuple

from fastapi import Depends, FastAPI, Header, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.database import (
    Assessment,
    AssessmentMetric,
    HealthProfile,
    MLModel,
    MedicalIndicator,
    PredictionResult,
    ShapExplanation,
    User,
    evaluate_metric_status,
    get_db,
    hash_password,
    seed_database,
    utc_now_iso,
    verify_password,
)
from app.ml_engine import (
    ClinicalValidationError,
    DISCLAIMER_SCREENING,
    HealthAIMLEngine,
    ModelArtifactMissingError,
    calculate_age,
    classify_bmi_wpro,
    ml_engine,
)
from ml.train_models import MODEL_SPECS, N_SAMPLES_PER_DISEASE, generate_disease_dataset

logger = logging.getLogger("healthai")

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
SECRET_KEY_FILE = BASE_DIR / ".secret_key"


def _load_or_create_secret_key(secret_file: Path = SECRET_KEY_FILE) -> str:
    """Load HMAC signing key from HEALTHAI_SECRET_KEY env var or local .secret_key file (256-bit random)."""
    env_key = (os.environ.get("HEALTHAI_SECRET_KEY") or "").strip()
    if env_key:
        return env_key
    if secret_file.exists():
        stored = secret_file.read_text(encoding="utf-8").strip()
        if stored:
            return stored
    generated = secrets.token_hex(32)
    secret_file.write_text(generated, encoding="utf-8")
    return generated


SECRET_KEY = _load_or_create_secret_key()
TOKEN_TTL_SECONDS = 12 * 3600
ACTIVE_USER_STATUSES = {"Hoạt động", "Active"}


def get_ml_engine() -> HealthAIMLEngine:
    return ml_engine


# ---------------------------------------------------------------------------
# Signed Bearer Token Helpers (HMAC-SHA256)
# ---------------------------------------------------------------------------

def _b64url_encode(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode("ascii")


def _b64url_decode(data_str: str) -> bytes:
    padding = "=" * (-len(data_str) % 4)
    return base64.urlsafe_b64decode(data_str + padding)


def create_access_token(
    user_id: int,
    role: str,
    ttl_seconds: int = TOKEN_TTL_SECONDS,
    secret_key: str = SECRET_KEY,
) -> str:
    payload = {
        "user_id": int(user_id),
        "role": str(role),
        "exp": int(time.time()) + int(ttl_seconds),
    }
    payload_bytes = json.dumps(payload, separators=(",", ":"), sort_keys=True).encode("utf-8")
    payload_b64 = _b64url_encode(payload_bytes)
    sig = hmac.new(
        secret_key.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    sig_b64 = _b64url_encode(sig)
    return f"{payload_b64}.{sig_b64}"


def decode_access_token(token: str, secret_key: str = SECRET_KEY) -> Dict[str, Any]:
    if not token or "." not in token:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token không hợp lệ hoặc thiếu định dạng.",
        )
    parts = token.split(".")
    if len(parts) != 2:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token không hợp lệ.",
        )
    payload_b64, sig_b64 = parts
    expected_sig = hmac.new(
        secret_key.encode("utf-8"),
        payload_b64.encode("ascii"),
        hashlib.sha256,
    ).digest()
    try:
        provided_sig = _b64url_decode(sig_b64)
        if not hmac.compare_digest(expected_sig, provided_sig):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Chữ ký token không hợp lệ.",
            )
        payload = json.loads(_b64url_decode(payload_b64).decode("utf-8"))
    except HTTPException:
        raise
    except Exception as exc:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Không thể giải mã token.",
        ) from exc

    exp = payload.get("exp")
    if not isinstance(exp, (int, float)) or time.time() >= float(exp):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Phiên đăng nhập đã hết hạn (quá 12 giờ). Vui lòng đăng nhập lại.",
        )
    return payload


def get_current_user(
    authorization: Optional[str] = Header(default=None),
    db: Session = Depends(get_db),
) -> User:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Thiếu Bearer token xác thực.",
        )
    token = authorization.split(" ", 1)[1].strip()
    payload = decode_access_token(token)
    user_id = payload.get("user_id")
    if user_id is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token thiếu thông tin người dùng.",
        )

    user = db.execute(select(User).where(User.UserID == int(user_id))).scalar_one_or_none()
    if user is None:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Tài khoản không tồn tại.",
        )
    if user.Status not in ACTIVE_USER_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Tài khoản đang bị khóa hoặc ngừng hoạt động.",
        )
    if payload.get("role") != user.Role:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Quyền tài khoản đã thay đổi. Vui lòng đăng nhập lại.",
        )
    return user


def require_admin(current_user: User = Depends(get_current_user)) -> User:
    if current_user.Role != "Admin":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Chức năng này chỉ dành cho Quản trị viên (Admin).",
        )
    return current_user


# ---------------------------------------------------------------------------
# Pydantic Request Schemas
# ---------------------------------------------------------------------------

class RegisterRequest(BaseModel):
    full_name: str = Field(..., min_length=2, max_length=120)
    email: str = Field(..., min_length=5, max_length=160)
    password: str = Field(..., min_length=6, max_length=128)
    date_of_birth: str = Field(default="1990-01-01")
    gender: Literal["Male", "Female", "Other"] = "Male"
    height_cm: Optional[float] = Field(default=168.0, ge=50.0, le=250.0)
    weight_kg: Optional[float] = Field(default=64.0, ge=10.0, le=300.0)
    role: Optional[str] = None  # Ignored: public registration ALWAYS forces 'User'


class LoginRequest(BaseModel):
    email: str
    password: str


class ProfileUpdateRequest(BaseModel):
    date_of_birth: Optional[str] = None
    gender: Optional[Literal["Male", "Female", "Other"]] = None
    blood_type: Optional[str] = None
    height_cm: Optional[float] = Field(default=None, ge=50.0, le=250.0)
    weight_kg: Optional[float] = Field(default=None, ge=10.0, le=300.0)
    family_history_diabetes: Optional[bool] = None
    family_history_cardio: Optional[bool] = None
    personal_medical_history: Optional[str] = None
    allergies: Optional[str] = None
    smoking_status: Optional[Literal["Never", "Former", "Current"]] = None
    alcohol_consumption: Optional[Literal["None", "Moderate", "Heavy"]] = None
    physical_activity_level: Optional[Literal["Sedentary", "Moderate", "Active"]] = None
    sleep_hours_per_day: Optional[float] = Field(default=None, ge=2.0, le=16.0)


class AssessmentCreateRequest(BaseModel):
    profile_id: Optional[int] = None
    metrics: Dict[str, Optional[float]]
    creatinine_unit: str = "µmol/L"
    notes: Optional[str] = None


class WhatIfRequest(BaseModel):
    disease_type: Literal["Cardiovascular", "Diabetes", "CKD"]
    assessment_id: Optional[int] = None
    overrides: Optional[Dict[str, Any]] = None


class ThresholdUpdateRequest(BaseModel):
    threshold_low: float = Field(..., gt=0.0, lt=1.0)
    threshold_high: float = Field(..., gt=0.0, lt=1.0)


class AdminUserUpdateRequest(BaseModel):
    role: Optional[Literal["User", "Admin"]] = None
    status: Optional[Literal["Hoạt động", "Active", "Khóa", "Inactive"]] = None


# ---------------------------------------------------------------------------
# Serialization Helpers
# ---------------------------------------------------------------------------

def _profile_to_dict(profile: HealthProfile) -> Dict[str, Any]:
    bmi_val = None
    bmi_wpro = None
    if profile.HeightCm and profile.WeightKg and profile.HeightCm > 0:
        bmi_val = round(profile.WeightKg / ((profile.HeightCm / 100.0) ** 2), 2)
        bmi_wpro = classify_bmi_wpro(bmi_val)
    return {
        "profile_id": profile.ProfileID,
        "user_id": profile.UserID,
        "patient_code": profile.PatientCode,
        "date_of_birth": profile.DateOfBirth,
        "age": calculate_age(profile.DateOfBirth),
        "gender": profile.Gender,
        "blood_type": profile.BloodType,
        "height_cm": profile.HeightCm,
        "weight_kg": profile.WeightKg,
        "bmi": bmi_val,
        "bmi_wpro": bmi_wpro,
        "family_history_diabetes": bool(profile.FamilyHistoryDiabetes),
        "family_history_cardio": bool(profile.FamilyHistoryCardio),
        "personal_medical_history": profile.PersonalMedicalHistory,
        "allergies": profile.Allergies,
        "smoking_status": profile.SmokingStatus,
        "alcohol_consumption": profile.AlcoholConsumption,
        "physical_activity_level": profile.PhysicalActivityLevel,
        "sleep_hours_per_day": profile.SleepHoursPerDay,
        "updated_at": profile.UpdatedAt,
    }


def _profile_model_dict(profile: HealthProfile) -> Dict[str, Any]:
    return {
        "ProfileID": profile.ProfileID,
        "UserID": profile.UserID,
        "DateOfBirth": profile.DateOfBirth,
        "Gender": profile.Gender,
        "HeightCm": profile.HeightCm,
        "WeightKg": profile.WeightKg,
        "FamilyHistoryDiabetes": bool(profile.FamilyHistoryDiabetes),
        "FamilyHistoryCardio": bool(profile.FamilyHistoryCardio),
        "SmokingStatus": profile.SmokingStatus,
        "AlcoholConsumption": profile.AlcoholConsumption,
        "PhysicalActivityLevel": profile.PhysicalActivityLevel,
        "SleepHoursPerDay": profile.SleepHoursPerDay,
    }


def _serialize_assessment(assessment: Assessment, db: Session) -> Dict[str, Any]:
    indicators_by_id = {
        ind.IndicatorID: ind
        for ind in db.execute(select(MedicalIndicator)).scalars().all()
    }
    metrics_out = []
    for m in assessment.metrics:
        ind = indicators_by_id.get(m.IndicatorID)
        metrics_out.append(
            {
                "metric_id": m.MetricID,
                "indicator_id": m.IndicatorID,
                "indicator_code": ind.IndicatorCode if ind else None,
                "indicator_name": ind.IndicatorName if ind else None,
                "unit": ind.Unit if ind else None,
                "metric_value": m.MetricValue,
                "evaluation_status": m.EvaluationStatus,
            }
        )

    preds_out = []
    for p in assessment.predictions:
        shaps_out = []
        for s in sorted(p.shap_explanations, key=lambda x: abs(x.ShapPercentage), reverse=True):
            ind = indicators_by_id.get(s.IndicatorID)
            shaps_out.append(
                {
                    "shap_id": s.ShapID,
                    "indicator_id": s.IndicatorID,
                    "indicator_code": ind.IndicatorCode if ind else None,
                    "indicator_name": ind.IndicatorName if ind else None,
                    "snapshot_value": s.IndicatorSnapshotValue,
                    "shap_percentage": s.ShapPercentage,
                    "impact_direction": s.ImpactDirection,
                }
            )
        try:
            recs = json.loads(p.Recommendations) if p.Recommendations else []
        except json.JSONDecodeError:
            recs = [p.Recommendations]
        try:
            domino = json.loads(p.DominoInsight) if p.DominoInsight else {}
        except json.JSONDecodeError:
            domino = {"summary": p.DominoInsight}
        spread = round(max(0.0, float(p.RiskMaxUncertainty) - float(p.RiskMinUncertainty)), 2)
        if spread == 0.0:
            u_level = "Thấp"
        elif spread < 10.0:
            u_level = "Thấp"
        elif spread <= 25.0:
            u_level = "Trung bình"
        else:
            u_level = "Cao"
        model_ref = p.model
        preds_out.append(
            {
                "result_id": p.ResultID,
                "model_id": p.ModelID,
                "model_name": model_ref.ModelName if model_ref else None,
                "algorithm_name": model_ref.AlgorithmName if model_ref else None,
                "disease_type": p.DiseaseType,
                "risk_percentage": p.RiskPercentage,
                "risk_min_uncertainty": p.RiskMinUncertainty,
                "risk_max_uncertainty": p.RiskMaxUncertainty,
                "uncertainty_spread": spread,
                "uncertainty_level": u_level,
                "risk_level": p.RiskLevel,
                "thresholds": (
                    {"t_low": model_ref.ThresholdLow, "t_high": model_ref.ThresholdHigh}
                    if model_ref
                    else None
                ),
                "change_from_last_month": p.ChangeFromLastMonth,
                "medical_narration": p.MedicalNarration,
                "recommendations": recs,
                "domino_insight": domino,
                "shap_explanations": shaps_out,
            }
        )

    bmi_wpro = classify_bmi_wpro(assessment.CalculatedBMI) if assessment.CalculatedBMI else None
    return {
        "assessment_id": assessment.AssessmentID,
        "assessment_code": assessment.AssessmentCode,
        "profile_id": assessment.ProfileID,
        "assessment_date": assessment.AssessmentDate,
        "current_height_cm": assessment.CurrentHeightCm,
        "current_weight_kg": assessment.CurrentWeightKg,
        "calculated_bmi": assessment.CalculatedBMI,
        "bmi_wpro": bmi_wpro,
        "status": assessment.Status,
        "notes": assessment.Notes,
        "metrics": metrics_out,
        "predictions": preds_out,
        "disclaimer": DISCLAIMER_SCREENING,
    }


def _get_user_profile_or_404(user: User, db: Session, profile_id: Optional[int] = None) -> HealthProfile:
    if profile_id is not None:
        profile = db.execute(
            select(HealthProfile).where(HealthProfile.ProfileID == profile_id)
        ).scalar_one_or_none()
        if profile is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy hồ sơ sức khỏe.")
        if profile.UserID != user.UserID:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Không có quyền truy cập hồ sơ sức khỏe của người dùng khác.",
            )
        return profile

    profile = db.execute(
        select(HealthProfile).where(HealthProfile.UserID == user.UserID)
    ).scalar_one_or_none()
    if profile is None:
        raise HTTPException(status_code=404, detail="Người dùng chưa có hồ sơ sức khỏe.")
    return profile


def _get_validation_split_for_disease(disease: str) -> Tuple[Any, Any]:
    """
    Deterministically reconstruct ONLY the Validation split (15% Val) matching ml/train_models.py
    without ever touching or evaluating on the Test split.
    """
    spec = next((s for s in MODEL_SPECS if s["disease"] == disease), None)
    if spec is None:
        raise HTTPException(status_code=404, detail=f"Không tìm thấy cấu hình bệnh: {disease}")

    X, y = generate_disease_dataset(
        disease=disease,
        n_samples=N_SAMPLES_PER_DISEASE,
        seed=spec["seed"],
    )
    _, X_temp, _, y_temp = train_test_split(
        X, y, test_size=0.30, stratify=y, random_state=42
    )
    X_val, _, y_val, _ = train_test_split(
        X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
    )
    return X_val, y_val


# ---------------------------------------------------------------------------
# FastAPI App
# ---------------------------------------------------------------------------

app = FastAPI(
    title="HealthAI API",
    description="Hệ thống hỗ trợ phân tích và đánh giá nguy cơ sức khỏe Tim mạch - Tiểu đường - Thận mạn bằng Machine Learning & XAI.",
    version="2.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
def _on_startup() -> None:
    if os.environ.get("HEALTHAI_SKIP_STARTUP_SEED") != "1":
        seed_database()


@app.get("/api/health")
def health_check(engine: HealthAIMLEngine = Depends(get_ml_engine)) -> Dict[str, Any]:
    models_status = {}
    for disease in ("Cardiovascular", "Diabetes", "CKD"):
        try:
            engine.get_bundle(disease)
            models_status[disease] = "loaded"
        except ModelArtifactMissingError as exc:
            models_status[disease] = f"missing: {exc}"
    return {"status": "ok", "models": models_status}


# ---------------------------------------------------------------------------
# Auth Endpoints
# ---------------------------------------------------------------------------

@app.post("/api/auth/register", status_code=status.HTTP_201_CREATED)
def register(payload: RegisterRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    existing = db.execute(select(User).where(User.Email == email_norm)).scalar_one_or_none()
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email đã được đăng ký trong hệ thống.",
        )

    # Public registration ALWAYS forces Role='User' regardless of client input
    new_user = User(
        FullName=payload.full_name.strip(),
        Email=email_norm,
        PasswordHash=hash_password(payload.password),
        Role="User",
        Status="Hoạt động",
        CreatedAt=utc_now_iso(),
    )
    db.add(new_user)
    db.flush()

    profile = HealthProfile(
        UserID=new_user.UserID,
        PatientCode=f"BN-2026-{new_user.UserID:04d}",
        DateOfBirth=payload.date_of_birth,
        Gender=payload.gender,
        HeightCm=payload.height_cm,
        WeightKg=payload.weight_kg,
        FamilyHistoryDiabetes=False,
        FamilyHistoryCardio=False,
        SmokingStatus="Never",
        AlcoholConsumption="None",
        PhysicalActivityLevel="Moderate",
        SleepHoursPerDay=7.0,
        UpdatedAt=utc_now_iso(),
    )
    db.add(profile)
    db.commit()
    db.refresh(new_user)
    db.refresh(profile)

    token = create_access_token(user_id=new_user.UserID, role=new_user.Role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in_seconds": TOKEN_TTL_SECONDS,
        "user": {
            "user_id": new_user.UserID,
            "full_name": new_user.FullName,
            "email": new_user.Email,
            "role": new_user.Role,
            "status": new_user.Status,
            "profile_id": profile.ProfileID,
        },
    }


@app.post("/api/auth/login")
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> Dict[str, Any]:
    email_norm = payload.email.strip().lower()
    user = db.execute(select(User).where(User.Email == email_norm)).scalar_one_or_none()
    if user is None or not verify_password(payload.password, user.PasswordHash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Email hoặc mật khẩu không chính xác.",
        )
    if user.Status not in ACTIVE_USER_STATUSES:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Tài khoản đang bị khóa hoặc ngừng hoạt động.",
        )

    profile = db.execute(
        select(HealthProfile).where(HealthProfile.UserID == user.UserID)
    ).scalar_one_or_none()

    token = create_access_token(user_id=user.UserID, role=user.Role)
    return {
        "access_token": token,
        "token_type": "bearer",
        "expires_in_seconds": TOKEN_TTL_SECONDS,
        "user": {
            "user_id": user.UserID,
            "full_name": user.FullName,
            "email": user.Email,
            "role": user.Role,
            "status": user.Status,
            "profile_id": profile.ProfileID if profile else None,
        },
    }


@app.get("/api/auth/me")
def get_me(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    profile = db.execute(
        select(HealthProfile).where(HealthProfile.UserID == current_user.UserID)
    ).scalar_one_or_none()
    return {
        "user_id": current_user.UserID,
        "full_name": current_user.FullName,
        "email": current_user.Email,
        "role": current_user.Role,
        "status": current_user.Status,
        "profile_id": profile.ProfileID if profile else None,
    }


# ---------------------------------------------------------------------------
# Indicators & Health Profile Endpoints
# ---------------------------------------------------------------------------

@app.get("/api/indicators")
def list_indicators(db: Session = Depends(get_db)) -> List[Dict[str, Any]]:
    indicators = db.execute(
        select(MedicalIndicator).order_by(MedicalIndicator.IndicatorID)
    ).scalars().all()
    return [
        {
            "indicator_id": ind.IndicatorID,
            "indicator_code": ind.IndicatorCode,
            "indicator_name": ind.IndicatorName,
            "category": ind.Category,
            "unit": ind.Unit,
            "normal_min": ind.NormalMin,
            "normal_max": ind.NormalMax,
            "valid_min": ind.ValidMin,
            "valid_max": ind.ValidMax,
            "description": ind.Description,
        }
        for ind in indicators
    ]


@app.get("/api/profile")
def get_my_profile(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    profile = _get_user_profile_or_404(current_user, db)
    return _profile_to_dict(profile)


@app.put("/api/profile")
def update_my_profile(
    payload: ProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    profile = _get_user_profile_or_404(current_user, db)
    return _apply_profile_update(profile, payload, db)


@app.get("/api/profiles/{profile_id}")
def get_profile_by_id(
    profile_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    profile = _get_user_profile_or_404(current_user, db, profile_id=profile_id)
    return _profile_to_dict(profile)


@app.put("/api/profiles/{profile_id}")
def update_profile_by_id(
    profile_id: int,
    payload: ProfileUpdateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    profile = _get_user_profile_or_404(current_user, db, profile_id=profile_id)
    return _apply_profile_update(profile, payload, db)


def _apply_profile_update(
    profile: HealthProfile,
    payload: ProfileUpdateRequest,
    db: Session,
) -> Dict[str, Any]:
    field_map = {
        "date_of_birth": "DateOfBirth",
        "gender": "Gender",
        "blood_type": "BloodType",
        "height_cm": "HeightCm",
        "weight_kg": "WeightKg",
        "family_history_diabetes": "FamilyHistoryDiabetes",
        "family_history_cardio": "FamilyHistoryCardio",
        "personal_medical_history": "PersonalMedicalHistory",
        "allergies": "Allergies",
        "smoking_status": "SmokingStatus",
        "alcohol_consumption": "AlcoholConsumption",
        "physical_activity_level": "PhysicalActivityLevel",
        "sleep_hours_per_day": "SleepHoursPerDay",
    }
    updates = payload.model_dump(exclude_unset=True)
    for req_field, orm_col in field_map.items():
        if req_field in updates and updates[req_field] is not None:
            setattr(profile, orm_col, updates[req_field])
    profile.UpdatedAt = utc_now_iso()
    db.commit()
    db.refresh(profile)
    return _profile_to_dict(profile)


# ---------------------------------------------------------------------------
# Assessments & ML Predictions
# ---------------------------------------------------------------------------

@app.post("/api/assessments", status_code=status.HTTP_201_CREATED)
def create_assessment(
    payload: AssessmentCreateRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    engine: HealthAIMLEngine = Depends(get_ml_engine),
) -> Dict[str, Any]:
    profile = _get_user_profile_or_404(current_user, db, profile_id=payload.profile_id)

    indicators = db.execute(select(MedicalIndicator)).scalars().all()
    indicators_by_code = {ind.IndicatorCode: ind for ind in indicators}
    indicator_bounds: Dict[str, Tuple[float, float]] = {
        ind.IndicatorCode: (float(ind.ValidMin), float(ind.ValidMax))
        for ind in indicators
    }

    # Check active ML models in DB for current thresholds & ModelIDs
    active_models = {
        m.DiseaseType: m
        for m in db.execute(select(MLModel).where(MLModel.IsActive == True)).scalars().all()
    }
    if len(active_models) < 3:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Hệ thống chưa có đủ 3 mô hình ML hoạt động trong cơ sở dữ liệu.",
        )

    threshold_overrides = {
        d: (float(m.ThresholdLow), float(m.ThresholdHigh))
        for d, m in active_models.items()
    }

    # Validate & run ML/XAI engine before DB writes
    try:
        analysis = engine.assess_all(
            profile=_profile_model_dict(profile),
            metrics=payload.metrics,
            indicator_bounds=indicator_bounds,
            creatinine_unit=payload.creatinine_unit,
            threshold_overrides=threshold_overrides,
        )
    except (ClinicalValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except ModelArtifactMissingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Mô hình ML không khả dụng: {exc}",
        ) from exc

    # Find previous assessment for ChangeFromLastMonth
    prev_assessment = db.execute(
        select(Assessment)
        .where(Assessment.ProfileID == profile.ProfileID)
        .order_by(Assessment.AssessmentDate.desc(), Assessment.AssessmentID.desc())
        .limit(1)
    ).scalar_one_or_none()
    prev_risk_by_disease: Dict[str, float] = {}
    if prev_assessment is not None:
        for pr in prev_assessment.predictions:
            prev_risk_by_disease[pr.DiseaseType] = float(pr.RiskPercentage)

    fv = analysis["feature_values"]
    derived_notes = analysis["derived_notes"]

    h_cm = payload.metrics.get("HEIGHT") or profile.HeightCm
    w_kg = payload.metrics.get("WEIGHT") or profile.WeightKg
    calc_bmi = fv.get("BMI")

    # Persist Assessments, AssessmentMetrics, PredictionResults, ShapExplanations in ONE atomic transaction
    try:
        now_iso = utc_now_iso()
        assessment_code = f"AS-{int(time.time() * 1000)}"
        assessment = Assessment(
            AssessmentCode=assessment_code,
            ProfileID=profile.ProfileID,
            AssessmentDate=now_iso,
            CurrentHeightCm=float(h_cm) if h_cm is not None else None,
            CurrentWeightKg=float(w_kg) if w_kg is not None else None,
            CalculatedBMI=float(calc_bmi) if calc_bmi is not None else None,
            Status="Completed",
            Notes=payload.notes,
        )
        db.add(assessment)
        db.flush()

        # Save provided + derived indicator metrics
        metrics_to_persist = {
            k: float(v)
            for k, v in payload.metrics.items()
            if v is not None and k in indicators_by_code
        }
        if "BMI" not in metrics_to_persist and calc_bmi is not None and "BMI" in indicators_by_code:
            metrics_to_persist["BMI"] = float(calc_bmi)
        if (
            "EGFR" not in metrics_to_persist
            and derived_notes.get("EGFR_derived_ckd_epi_2021") is not None
            and "EGFR" in indicators_by_code
        ):
            metrics_to_persist["EGFR"] = float(derived_notes["EGFR_derived_ckd_epi_2021"])

        for code, val in metrics_to_persist.items():
            ind = indicators_by_code[code]
            db.add(
                AssessmentMetric(
                    AssessmentID=assessment.AssessmentID,
                    IndicatorID=ind.IndicatorID,
                    MetricValue=val,
                    EvaluationStatus=evaluate_metric_status(val, ind),
                )
            )

        for disease, pred in analysis["predictions"].items():
            model_row = active_models[disease]
            prev_r = prev_risk_by_disease.get(disease)
            delta = round(pred["risk_percentage"] - prev_r, 2) if prev_r is not None else None

            pred_row = PredictionResult(
                AssessmentID=assessment.AssessmentID,
                ModelID=model_row.ModelID,
                DiseaseType=disease,
                RiskPercentage=pred["risk_percentage"],
                RiskMinUncertainty=pred["risk_min_uncertainty"],
                RiskMaxUncertainty=pred["risk_max_uncertainty"],
                RiskLevel=pred["risk_level"],
                ChangeFromLastMonth=delta,
                MedicalNarration=pred["medical_narration"],
                Recommendations=json.dumps(pred["recommendations"], ensure_ascii=False),
                DominoInsight=json.dumps(pred["domino_insight"], ensure_ascii=False),
            )
            db.add(pred_row)
            db.flush()

            for s_item in pred["shap_explanations"]:
                ind_code = s_item.get("indicator_code")
                if ind_code and ind_code in indicators_by_code:
                    db.add(
                        ShapExplanation(
                            ResultID=pred_row.ResultID,
                            IndicatorID=indicators_by_code[ind_code].IndicatorID,
                            IndicatorSnapshotValue=float(s_item["snapshot_value"]),
                            ShapPercentage=float(s_item["shap_percentage"]),
                            ImpactDirection=s_item["impact_direction"],
                        )
                    )

        db.commit()
        db.refresh(assessment)
    except Exception as exc:
        db.rollback()
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Lỗi giao dịch lưu kết quả đánh giá: {exc}",
        ) from exc

    serialized = _serialize_assessment(assessment, db)
    # Attach extended real-time ML/XAI analytics (uncertainty spread, OAT Top-1 missing indicator, full SHAP unit notes)
    serialized["derived_notes"] = derived_notes
    serialized["ml_details"] = analysis["predictions"]
    serialized["domino_insight"] = analysis["domino_insight"]
    return serialized


@app.get("/api/assessments")
def list_my_assessments(
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    profile = _get_user_profile_or_404(current_user, db)
    assessments = db.execute(
        select(Assessment)
        .where(Assessment.ProfileID == profile.ProfileID)
        .order_by(Assessment.AssessmentDate.desc(), Assessment.AssessmentID.desc())
    ).scalars().all()
    return [_serialize_assessment(a, db) for a in assessments]


@app.get("/api/assessments/{assessment_id}")
def get_assessment_detail(
    assessment_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    assessment = db.execute(
        select(Assessment).where(Assessment.AssessmentID == assessment_id)
    ).scalar_one_or_none()
    if assessment is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy kỳ đánh giá.")
    if assessment.profile.UserID != current_user.UserID:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Không có quyền truy cập kỳ đánh giá của người dùng khác.",
        )
    return _serialize_assessment(assessment, db)


@app.get("/api/predictions/{result_id}")
def get_prediction_detail(
    result_id: int,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    pred = db.execute(
        select(PredictionResult).where(PredictionResult.ResultID == result_id)
    ).scalar_one_or_none()
    if pred is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy kết quả dự báo.")
    if pred.assessment.profile.UserID != current_user.UserID:
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Không có quyền truy cập kết quả dự báo của người dùng khác.",
        )
    serialized = _serialize_assessment(pred.assessment, db)
    match = next((p for p in serialized["predictions"] if p["result_id"] == result_id), None)
    return match or {}


# ---------------------------------------------------------------------------
# What-If Simulator
# ---------------------------------------------------------------------------

@app.post("/api/ml/what-if")
def run_what_if(
    payload: WhatIfRequest,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
    engine: HealthAIMLEngine = Depends(get_ml_engine),
) -> Dict[str, Any]:
    profile = _get_user_profile_or_404(current_user, db)

    if payload.assessment_id is not None:
        assessment = db.execute(
            select(Assessment).where(Assessment.AssessmentID == payload.assessment_id)
        ).scalar_one_or_none()
        if assessment is None:
            raise HTTPException(status_code=404, detail="Không tìm thấy kỳ đánh giá.")
        if assessment.profile.UserID != current_user.UserID:
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="Không có quyền mô phỏng trên dữ liệu của người dùng khác.",
            )
    else:
        assessment = db.execute(
            select(Assessment)
            .where(Assessment.ProfileID == profile.ProfileID)
            .order_by(Assessment.AssessmentDate.desc(), Assessment.AssessmentID.desc())
            .limit(1)
        ).scalar_one_or_none()

    base_metrics: Dict[str, Optional[float]] = {}
    if assessment is not None:
        indicators_by_id = {
            ind.IndicatorID: ind.IndicatorCode
            for ind in db.execute(select(MedicalIndicator)).scalars().all()
        }
        for m in assessment.metrics:
            code = indicators_by_id.get(m.IndicatorID)
            if code:
                base_metrics[code] = float(m.MetricValue)
        if "HEIGHT" not in base_metrics and assessment.CurrentHeightCm:
            base_metrics["HEIGHT"] = float(assessment.CurrentHeightCm)
        if "WEIGHT" not in base_metrics and assessment.CurrentWeightKg:
            base_metrics["WEIGHT"] = float(assessment.CurrentWeightKg)
    else:
        if profile.HeightCm:
            base_metrics["HEIGHT"] = float(profile.HeightCm)
        if profile.WeightKg:
            base_metrics["WEIGHT"] = float(profile.WeightKg)

    active_model = db.execute(
        select(MLModel).where(
            MLModel.DiseaseType == payload.disease_type,
            MLModel.IsActive == True,
        )
    ).scalar_one_or_none()

    t_low_ov = float(active_model.ThresholdLow) if active_model else None
    t_high_ov = float(active_model.ThresholdHigh) if active_model else None

    try:
        return engine.simulate_what_if(
            disease=payload.disease_type,
            profile=_profile_model_dict(profile),
            base_metrics=base_metrics,
            overrides=payload.overrides,
            t_low_override=t_low_ov,
            t_high_override=t_high_ov,
        )
    except (ClinicalValidationError, ValueError) as exc:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            detail=str(exc),
        ) from exc
    except ModelArtifactMissingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Mô hình ML không khả dụng: {exc}",
        ) from exc


# ---------------------------------------------------------------------------
# Admin Endpoints (Models, Threshold Versioning & Validation Metrics, Users)
# ---------------------------------------------------------------------------

@app.get("/api/admin/models")
def admin_list_models(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
    engine: HealthAIMLEngine = Depends(get_ml_engine),
) -> Dict[str, Any]:
    models = db.execute(select(MLModel).order_by(MLModel.ModelID)).scalars().all()
    try:
        metadata = engine.load_metadata()
    except ModelArtifactMissingError:
        metadata = {"models": {}}

    items = []
    for m in models:
        meta_m = metadata.get("models", {}).get(m.DiseaseType, {})
        items.append(
            {
                "model_id": m.ModelID,
                "model_name": m.ModelName,
                "disease_type": m.DiseaseType,
                "algorithm_name": m.AlgorithmName,
                "version": m.Version,
                "file_path": m.FilePath,
                "accuracy": m.Accuracy,
                "precision_score": m.PrecisionScore,
                "recall_score": m.RecallScore,
                "f1_score": m.F1Score,
                "f2_score": m.F2Score,
                "pr_auc": m.PrAuc,
                "brier_score": m.BrierScore,
                "threshold_low": m.ThresholdLow,
                "threshold_high": m.ThresholdHigh,
                "is_active": bool(m.IsActive),
                "trained_date": m.TrainedDate,
                "fairness_audit": meta_m.get("fairness_audit"),
            }
        )
    return {"models": items}


@app.get("/api/admin/overview")
def admin_overview(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    users = db.execute(select(User)).scalars().all()
    assessments = db.execute(select(Assessment)).scalars().all()
    active_models = db.execute(select(MLModel).where(MLModel.IsActive == True)).scalars().all()
    f1_vals = [float(m.F1Score) for m in active_models if m.F1Score is not None]
    f2_vals = [float(m.F2Score) for m in active_models if m.F2Score is not None]
    return {
        "total_users": len(users),
        "active_users": sum(1 for u in users if u.Status in ACTIVE_USER_STATUSES),
        "total_assessments": len(assessments),
        "active_models_count": len(active_models),
        "avg_f1": round(sum(f1_vals) / len(f1_vals), 4) if f1_vals else 0.0,
        "avg_f2": round(sum(f2_vals) / len(f2_vals), 4) if f2_vals else 0.0,
    }


@app.get("/api/admin/users")
def admin_list_users(
    _admin: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> List[Dict[str, Any]]:
    users = db.execute(select(User).order_by(User.UserID)).scalars().all()
    return [
        {
            "user_id": u.UserID,
            "full_name": u.FullName,
            "email": u.Email,
            "role": u.Role,
            "status": u.Status,
            "created_at": u.CreatedAt,
        }
        for u in users
    ]


@app.put("/api/admin/users/{user_id}")
def admin_update_user(
    user_id: int,
    payload: AdminUserUpdateRequest,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
) -> Dict[str, Any]:
    target = db.execute(select(User).where(User.UserID == user_id)).scalar_one_or_none()
    if target is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy tài khoản người dùng.")
    if target.UserID == admin_user.UserID:
        if payload.status and payload.status not in ACTIVE_USER_STATUSES:
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Không thể tự khóa tài khoản quản trị viên đang đăng nhập.",
            )
        if payload.role and payload.role != "Admin":
            raise HTTPException(
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                detail="Không thể tự hạ quyền tài khoản quản trị viên đang đăng nhập.",
            )
    if payload.role is not None:
        target.Role = payload.role
    if payload.status is not None:
        target.Status = payload.status
    db.commit()
    db.refresh(target)
    return {
        "user_id": target.UserID,
        "full_name": target.FullName,
        "email": target.Email,
        "role": target.Role,
        "status": target.Status,
        "created_at": target.CreatedAt,
    }


@app.put("/api/admin/models/{model_id}/thresholds")
def admin_update_thresholds(
    model_id: int,
    payload: ThresholdUpdateRequest,
    admin_user: User = Depends(require_admin),
    db: Session = Depends(get_db),
    engine: HealthAIMLEngine = Depends(get_ml_engine),
) -> Dict[str, Any]:
    if payload.threshold_low >= payload.threshold_high:
        raise HTTPException(
            status_code=status.HTTP_422_UNPROCESSABLE_ENTITY,
            detail="Ngưỡng thấp (ThresholdLow) phải nhỏ hơn ngưỡng cao (ThresholdHigh).",
        )

    model_row = db.execute(
        select(MLModel).where(MLModel.ModelID == model_id)
    ).scalar_one_or_none()
    if model_row is None:
        raise HTTPException(status_code=404, detail="Không tìm thấy mô hình ML.")

    try:
        bundle = engine.get_bundle(model_row.DiseaseType)
    except ModelArtifactMissingError as exc:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=f"Không thể hiệu chỉnh ngưỡng vì thiếu tệp mô hình: {exc}",
        ) from exc

    # Reconstruct ONLY the Validation split (never touching the Test split)
    X_val, y_val = _get_validation_split_for_disease(model_row.DiseaseType)
    val_probs = bundle["calibrated_model"].predict_proba(X_val)[:, 1]

    # Compute real Confusion Matrix & metrics on Validation set using ThresholdLow as screening trigger
    val_preds = (val_probs >= payload.threshold_low).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_val, val_preds, labels=[0, 1]).ravel()

    val_metrics = {
        "accuracy": round(float(accuracy_score(y_val, val_preds)), 4),
        "precision": round(float(precision_score(y_val, val_preds, zero_division=0)), 4),
        "recall": round(float(recall_score(y_val, val_preds, zero_division=0)), 4),
        "f1": round(float(f1_score(y_val, val_preds, zero_division=0)), 4),
        "f2": round(float(fbeta_score(y_val, val_preds, beta=2.0, zero_division=0)), 4),
    }
    cm_dict = {
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
    }

    tier_distribution = {
        "Low": int((val_probs < payload.threshold_low).sum()),
        "Medium": int(((val_probs >= payload.threshold_low) & (val_probs < payload.threshold_high)).sum()),
        "High": int((val_probs >= payload.threshold_high).sum()),
    }

    old_low = float(model_row.ThresholdLow)
    old_high = float(model_row.ThresholdHigh)

    model_row.ThresholdLow = round(float(payload.threshold_low), 4)
    model_row.ThresholdHigh = round(float(payload.threshold_high), 4)
    db.commit()
    db.refresh(model_row)

    # Append threshold change audit log
    log_entry = {
        "timestamp": utc_now_iso(),
        "admin_user_id": admin_user.UserID,
        "admin_email": admin_user.Email,
        "model_id": model_row.ModelID,
        "disease_type": model_row.DiseaseType,
        "old_threshold_low": old_low,
        "old_threshold_high": old_high,
        "new_threshold_low": model_row.ThresholdLow,
        "new_threshold_high": model_row.ThresholdHigh,
        "evaluated_split": "validation_only",
        "validation_sample_count": int(len(y_val)),
        "confusion_matrix": cm_dict,
        "validation_metrics": val_metrics,
    }
    log_path = engine.threshold_log_path
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(json.dumps(log_entry, ensure_ascii=False) + "\n")
    logger.info("Threshold updated for model_id=%s by %s: %s", model_id, admin_user.Email, log_entry)

    return {
        "model_id": model_row.ModelID,
        "disease_type": model_row.DiseaseType,
        "threshold_low": model_row.ThresholdLow,
        "threshold_high": model_row.ThresholdHigh,
        "evaluated_split": "validation_only",
        "validation_sample_count": int(len(y_val)),
        "confusion_matrix": cm_dict,
        "validation_metrics": val_metrics,
        "tier_distribution": tier_distribution,
        "audit_logged": True,
    }


@app.get("/api/admin/models/{model_id}/threshold-history")
def admin_threshold_history(
    model_id: int,
    _admin: User = Depends(require_admin),
    engine: HealthAIMLEngine = Depends(get_ml_engine),
) -> List[Dict[str, Any]]:
    log_path = engine.threshold_log_path
    if not log_path.exists():
        return []
    entries = []
    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            item = json.loads(line)
            if item.get("model_id") == model_id:
                entries.append(item)
    return entries


# ---------------------------------------------------------------------------
# Static Frontend SPA Serving
# ---------------------------------------------------------------------------

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
def serve_spa() -> Any:
    index_file = STATIC_DIR / "index.html"
    if index_file.exists():
        return FileResponse(str(index_file))
    return JSONResponse(
        {
            "service": "HealthAI API",
            "status": "running",
            "docs_url": "/docs",
        }
    )
