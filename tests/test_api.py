"""
Independent Verification Test Suite for HealthAI (Phase 2A)
Uses an isolated temporary SQLite database (tmp_path / 'test_healthai.db')
via FastAPI dependency overrides so healthai.db demo data is never modified.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, event, select
from sqlalchemy.orm import Session, sessionmaker

# Prevent FastAPI startup hook from seeding the production healthai.db during tests
os.environ["HEALTHAI_SKIP_STARTUP_SEED"] = "1"

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.database import (
    Assessment,
    AssessmentMetric,
    Base,
    HealthProfile,
    MLModel,
    MedicalIndicator,
    PredictionResult,
    SEED_INDICATORS,
    ShapExplanation,
    User,
    get_db,
    hash_password,
)
from app.main import app, create_access_token, get_ml_engine
from app.ml_engine import (
    HealthAIMLEngine,
    calculate_egfr_ckd_epi_2021,
    classify_bmi_wpro,
)


@pytest.fixture()
def test_env(tmp_path: Path):
    """Create an isolated temporary SQLite DB, seed indicators/models/admin, and wire overrides."""
    test_db_path = tmp_path / "test_healthai.db"
    test_engine = create_engine(
        f"sqlite:///{test_db_path.as_posix()}",
        connect_args={"check_same_thread": False},
        future=True,
    )

    @event.listens_for(test_engine, "connect")
    def _set_pragma(dbapi_conn, _rec):
        cur = dbapi_conn.cursor()
        cur.execute("PRAGMA foreign_keys = ON;")
        cur.close()

    TestingSessionLocal = sessionmaker(
        bind=test_engine, autocommit=False, autoflush=False, future=True
    )
    Base.metadata.create_all(bind=test_engine)

    # Seed indicators, 3 active MLModels, and 1 Admin user in the temporary DB
    with TestingSessionLocal() as db:
        for ind_data in SEED_INDICATORS:
            db.add(MedicalIndicator(**ind_data))
        db.add_all(
            [
                MLModel(
                    ModelName="CardioGuard XGBoost v1.0",
                    DiseaseType="Cardiovascular",
                    AlgorithmName="XGBClassifier + CalibratedClassifierCV",
                    Version="1.0.0",
                    FilePath="artifacts/cardiovascular_model.joblib",
                    Accuracy=0.8724,
                    PrecisionScore=0.6928,
                    RecallScore=0.8779,
                    F1Score=0.7744,
                    F2Score=0.8333,
                    PrAuc=0.8549,
                    BrierScore=0.0836,
                    ThresholdLow=0.25,
                    ThresholdHigh=0.71,
                    IsActive=True,
                ),
                MLModel(
                    ModelName="DiabeSense LightGBM v1.0",
                    DiseaseType="Diabetes",
                    AlgorithmName="LGBMClassifier + CalibratedClassifierCV",
                    Version="1.0.0",
                    FilePath="artifacts/diabetes_model.joblib",
                    Accuracy=0.8476,
                    PrecisionScore=0.6839,
                    RecallScore=0.8742,
                    F1Score=0.7674,
                    F2Score=0.8281,
                    PrAuc=0.8534,
                    BrierScore=0.0965,
                    ThresholdLow=0.305,
                    ThresholdHigh=0.52,
                    IsActive=True,
                ),
                MLModel(
                    ModelName="RenalShield RandomForest v1.0",
                    DiseaseType="CKD",
                    AlgorithmName="RandomForestClassifier + CalibratedClassifierCV",
                    Version="1.0.0",
                    FilePath="artifacts/ckd_model.joblib",
                    Accuracy=0.8990,
                    PrecisionScore=0.7375,
                    RecallScore=0.9147,
                    F1Score=0.8166,
                    F2Score=0.8728,
                    PrAuc=0.8839,
                    BrierScore=0.0711,
                    ThresholdLow=0.275,
                    ThresholdHigh=0.545,
                    IsActive=True,
                ),
            ]
        )
        admin = User(
            FullName="Admin Test",
            Email="admin@test.vn",
            PasswordHash=hash_password("admin123"),
            Role="Admin",
            Status="Hoạt động",
        )
        db.add(admin)
        db.commit()

    isolated_ml_engine = HealthAIMLEngine(
        artifacts_dir=BASE_DIR / "artifacts",
        threshold_log_path=tmp_path / "threshold_history.jsonl",
    )

    def _override_get_db() -> Generator[Session, None, None]:
        db = TestingSessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = _override_get_db
    app.dependency_overrides[get_ml_engine] = lambda: isolated_ml_engine

    with TestClient(app) as client:
        yield {
            "client": client,
            "SessionLocal": TestingSessionLocal,
            "ml_engine": isolated_ml_engine,
            "tmp_path": tmp_path,
        }

    app.dependency_overrides.clear()
    test_engine.dispose()


def _register_and_login(client: TestClient, email: str, password: str = "secret123", **extra) -> dict:
    payload = {
        "full_name": extra.get("full_name", "Nguyen Van Test"),
        "email": email,
        "password": password,
        "date_of_birth": extra.get("date_of_birth", "1982-04-10"),
        "gender": extra.get("gender", "Male"),
        "height_cm": extra.get("height_cm", 170.0),
        "weight_kg": extra.get("weight_kg", 75.0),
    }
    if "role" in extra:
        payload["role"] = extra["role"]
    res = client.post("/api/auth/register", json=payload)
    assert res.status_code == 201, res.text
    return res.json()


# ---------------------------------------------------------------------------
# 1. Auth, Role Enforcement & Token Security
# ---------------------------------------------------------------------------

def test_register_forces_user_role_even_if_admin_requested(test_env):
    client = test_env["client"]
    data = _register_and_login(client, "attacker@test.vn", role="Admin")
    assert data["user"]["role"] == "User"

    with test_env["SessionLocal"]() as db:
        u = db.execute(select(User).where(User.Email == "attacker@test.vn")).scalar_one()
        assert u.Role == "User"
        assert u.Status == "Hoạt động"


def test_login_and_expired_or_tampered_token_rejected(test_env):
    client = test_env["client"]
    reg = _register_and_login(client, "user1@test.vn", password="pass1234")
    user_id = reg["user"]["user_id"]

    # Valid login
    login_res = client.post("/api/auth/login", json={"email": "user1@test.vn", "password": "pass1234"})
    assert login_res.status_code == 200
    valid_token = login_res.json()["access_token"]
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {valid_token}"}).status_code == 200

    # Expired token -> 401
    expired_token = create_access_token(user_id=user_id, role="User", ttl_seconds=-10)
    res_exp = client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    assert res_exp.status_code == 401

    # Tampered signature -> 401
    tampered = valid_token[:-4] + ("AAAA" if valid_token[-4:] != "AAAA" else "BBBB")
    res_bad = client.get("/api/auth/me", headers={"Authorization": f"Bearer {tampered}"})
    assert res_bad.status_code == 401

    # Locked/Inactive user in DB -> 401 even with valid token
    with test_env["SessionLocal"]() as db:
        u = db.execute(select(User).where(User.UserID == user_id)).scalar_one()
        u.Status = "Khóa"
        db.commit()
    res_locked = client.get("/api/auth/me", headers={"Authorization": f"Bearer {valid_token}"})
    assert res_locked.status_code == 401


# ---------------------------------------------------------------------------
# 2. Profile & Asian WPRO BMI Classification
# ---------------------------------------------------------------------------

def test_profile_update_and_wpro_bmi(test_env):
    client = test_env["client"]
    reg = _register_and_login(client, "bmi@test.vn")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    # 170cm, 69kg -> BMI 23.88 (Thừa cân nhẹ according to WPRO)
    res = client.put(
        "/api/profile",
        headers=headers,
        json={"height_cm": 170.0, "weight_kg": 69.0, "smoking_status": "Former"},
    )
    assert res.status_code == 200
    body = res.json()
    assert body["bmi"] == pytest.approx(23.88, abs=0.01)
    assert body["bmi_wpro"]["category"] == "Thừa cân nhẹ"

    assert classify_bmi_wpro(18.0)["category"] == "Gầy"
    assert classify_bmi_wpro(21.5)["category"] == "Bình thường"
    assert classify_bmi_wpro(24.0)["category"] == "Thừa cân nhẹ"
    assert classify_bmi_wpro(27.5)["category"] == "Tiền béo phì"
    assert classify_bmi_wpro(31.0)["category"] == "Béo phì"


# ---------------------------------------------------------------------------
# 3. Clinical Validation & CKD-EPI 2021 eGFR Conversion
# ---------------------------------------------------------------------------

def test_clinical_validation_rejects_invalid_bp_and_out_of_bounds(test_env):
    client = test_env["client"]
    reg = _register_and_login(client, "val@test.vn")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    # SYS_BP <= DIA_BP (80 / 120) -> 422
    res_bp = client.post(
        "/api/assessments",
        headers=headers,
        json={"metrics": {"SYS_BP": 80.0, "DIA_BP": 120.0}},
    )
    assert res_bp.status_code == 422

    # Out of ValidMin-ValidMax (GLUCOSE = 999 > 35.0) -> 422
    res_oob = client.post(
        "/api/assessments",
        headers=headers,
        json={"metrics": {"GLUCOSE": 999.0}},
    )
    assert res_oob.status_code == 422


def test_ckd_epi_2021_auto_conversion_from_umol_l(test_env):
    # Direct formula verification: Female, 50y, Scr = 61.88 umol/L (= 0.7 mg/dL = kappa)
    egfr_f = calculate_egfr_ckd_epi_2021(creatinine=61.88, age=50, gender="Female", unit="µmol/L")
    expected_f = round(142.0 * (1.0 ** -0.241) * (1.0 ** -1.200) * (0.9938 ** 50) * 1.012, 2)
    assert egfr_f == pytest.approx(expected_f, abs=0.05)

    # API integration: omit EGFR, supply CREATININ in µmol/L
    client = test_env["client"]
    reg = _register_and_login(client, "ckd@test.vn", date_of_birth="1976-01-01", gender="Female")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    res = client.post(
        "/api/assessments",
        headers=headers,
        json={
            "creatinine_unit": "µmol/L",
            "metrics": {
                "HEIGHT": 160.0,
                "WEIGHT": 58.0,
                "SYS_BP": 125.0,
                "DIA_BP": 80.0,
                "CREATININ": 88.4,
            },
        },
    )
    assert res.status_code == 201, res.text
    data = res.json()
    assert "EGFR_derived_ckd_epi_2021" in data["derived_notes"]
    derived_egfr = data["derived_notes"]["EGFR_derived_ckd_epi_2021"]
    assert 60.0 < derived_egfr < 120.0
    # EGFR must NOT appear in CKD missing_features because it was auto-computed
    assert "EGFR" not in data["ml_details"]["CKD"]["missing_features"]


# ---------------------------------------------------------------------------
# 4. Full-Indicator Assessment & Missing-Indicator Monte Carlo Uncertainty
# ---------------------------------------------------------------------------

def test_full_assessment_persistence_and_shap_integrity(test_env):
    client = test_env["client"]
    reg = _register_and_login(client, "full@test.vn", date_of_birth="1978-05-10", gender="Male")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    full_metrics = {
        "HEIGHT": 172.0,
        "WEIGHT": 82.0,
        "SYS_BP": 144.0,
        "DIA_BP": 92.0,
        "PULSE": 82.0,
        "GLUCOSE": 6.8,
        "HBA1C": 6.5,
        "CHOLESTEROL": 6.2,
        "TRIGLYCERIDE": 2.4,
        "CREATININ": 108.0,
        "ALBUMIN_ACR": 42.0,
        "BUN": 6.9,
        "EGFR": 72.0,
    }
    res = client.post("/api/assessments", headers=headers, json={"metrics": full_metrics})
    assert res.status_code == 201, res.text
    body = res.json()

    assert len(body["predictions"]) == 3
    for pred in body["predictions"]:
        assert pred["risk_min_uncertainty"] == pred["risk_percentage"]
        assert pred["risk_max_uncertainty"] == pred["risk_percentage"]
        assert "tham khảo" in pred["medical_narration"].lower()
        assert len(pred["shap_explanations"]) > 0
        for s in pred["shap_explanations"]:
            if s["shap_percentage"] > 0:
                assert s["impact_direction"] == "Increase"
            elif s["shap_percentage"] < 0:
                assert s["impact_direction"] == "Decrease"

    # Verify atomic persistence across all 4 assessment tables in temporary DB
    with test_env["SessionLocal"]() as db:
        assert len(db.execute(select(Assessment)).scalars().all()) == 1
        assert len(db.execute(select(AssessmentMetric)).scalars().all()) >= 13
        assert len(db.execute(select(PredictionResult)).scalars().all()) == 3
        assert len(db.execute(select(ShapExplanation)).scalars().all()) > 0


def test_missing_indicators_monte_carlo_uncertainty_and_top1_oat(test_env):
    client = test_env["client"]
    reg = _register_and_login(client, "mc@test.vn", date_of_birth="1975-02-01", gender="Male")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    # Provide only basic anthropometric & BP metrics; omit all blood/renal labs
    sparse_metrics = {
        "HEIGHT": 170.0,
        "WEIGHT": 78.0,
        "SYS_BP": 135.0,
        "DIA_BP": 85.0,
    }
    res1 = client.post("/api/assessments", headers=headers, json={"metrics": sparse_metrics})
    res2 = client.post("/api/assessments", headers=headers, json={"metrics": sparse_metrics})
    assert res1.status_code == 201, res1.text
    assert res2.status_code == 201, res2.text

    d1 = res1.json()
    d2 = res2.json()

    for disease in ("Cardiovascular", "Diabetes", "CKD"):
        det1 = d1["ml_details"][disease]
        det2 = d2["ml_details"][disease]
        assert len(det1["missing_features"]) > 0
        assert det1["risk_min_uncertainty"] <= det1["risk_percentage"] <= det1["risk_max_uncertainty"]
        assert det1["uncertainty_spread"] == pytest.approx(
            det1["risk_max_uncertainty"] - det1["risk_min_uncertainty"], abs=0.05
        )
        assert det1["uncertainty_spread"] > 0.0
        assert det1["uncertainty_level"] in ("Thấp", "Trung bình", "Cao")
        assert "N=100" in det1["uncertainty_note"]
        assert "tương quan" in det1["uncertainty_note"].lower()
        # Reproducibility with fixed seed
        assert det1["risk_percentage"] == det2["risk_percentage"]
        assert det1["risk_min_uncertainty"] == det2["risk_min_uncertainty"]
        assert det1["risk_max_uncertainty"] == det2["risk_max_uncertainty"]

        # Top-1 recommendation matches highest OAT sensitivity swing
        top1 = det1["top_missing_recommendation"]
        assert top1 is not None
        max_swing = max(item["swing_percentage"] for item in det1["missing_sensitivity"])
        assert top1["swing_percentage"] == max_swing


# ---------------------------------------------------------------------------
# 5. What-If Simulator Safety & Auto-Optimize
# ---------------------------------------------------------------------------

def test_what_if_locks_immutable_fields_enforces_bp_and_optimizes(test_env):
    client = test_env["client"]
    reg = _register_and_login(client, "whatif@test.vn", date_of_birth="1970-06-15", gender="Male")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    # Create high-risk baseline assessment
    client.post(
        "/api/assessments",
        headers=headers,
        json={
            "metrics": {
                "HEIGHT": 170.0,
                "WEIGHT": 86.0,
                "SYS_BP": 152.0,
                "DIA_BP": 96.0,
                "GLUCOSE": 7.6,
                "HBA1C": 7.1,
                "CHOLESTEROL": 6.4,
                "TRIGLYCERIDE": 2.9,
            }
        },
    )

    # Attempt to modify locked Age -> 422
    res_locked = client.post(
        "/api/ml/what-if",
        headers=headers,
        json={"disease_type": "Diabetes", "overrides": {"Age": 25}},
    )
    assert res_locked.status_code == 422

    # Violate SYS_BP >= DIA_BP + 15 -> 422
    res_bp = client.post(
        "/api/ml/what-if",
        headers=headers,
        json={"disease_type": "Cardiovascular", "overrides": {"SYS_BP": 110.0, "DIA_BP": 100.0}},
    )
    assert res_bp.status_code == 422

    # Custom WeightKg -> automatically recalculates BMI
    res_custom = client.post(
        "/api/ml/what-if",
        headers=headers,
        json={"disease_type": "Diabetes", "overrides": {"WeightKg": 68.0}},
    )
    assert res_custom.status_code == 200
    custom_body = res_custom.json()
    assert custom_body["simulated_values"]["BMI"] == pytest.approx(68.0 / (1.70 ** 2), abs=0.05)

    # Auto-Optimize mode (no overrides)
    res_auto = client.post(
        "/api/ml/what-if",
        headers=headers,
        json={"disease_type": "Diabetes"},
    )
    assert res_auto.status_code == 200
    auto_body = res_auto.json()
    assert auto_body["mode"] == "auto_optimize"
    assert auto_body["simulated_risk_percentage"] < auto_body["baseline_risk_percentage"]
    assert auto_body["locked_features"]["Gender"] == "Male"
    assert auto_body["l1_effort_score"] > 0
    assert "What-If" in auto_body["disclaimer"]


# ---------------------------------------------------------------------------
# 6. IDOR & RBAC Authorization Checks (403)
# ---------------------------------------------------------------------------

def test_idor_cross_user_and_user_to_admin_blocked_403(test_env):
    client = test_env["client"]
    user_a = _register_and_login(client, "usera@test.vn")
    user_b = _register_and_login(client, "userb@test.vn")

    headers_a = {"Authorization": f"Bearer {user_a['access_token']}"}
    headers_b = {"Authorization": f"Bearer {user_b['access_token']}"}

    b_profile_id = user_b["user"]["profile_id"]
    b_assess = client.post(
        "/api/assessments",
        headers=headers_b,
        json={"metrics": {"SYS_BP": 120.0, "DIA_BP": 80.0}},
    ).json()
    b_assessment_id = b_assess["assessment_id"]
    b_result_id = b_assess["predictions"][0]["result_id"]

    # Cross-user IDOR attempts -> all 403
    assert client.get(f"/api/profiles/{b_profile_id}", headers=headers_a).status_code == 403
    assert client.put(f"/api/profiles/{b_profile_id}", headers=headers_a, json={"weight_kg": 99.0}).status_code == 403
    assert client.get(f"/api/assessments/{b_assessment_id}", headers=headers_a).status_code == 403
    assert client.get(f"/api/predictions/{b_result_id}", headers=headers_a).status_code == 403
    assert (
        client.post(
            "/api/ml/what-if",
            headers=headers_a,
            json={"disease_type": "Cardiovascular", "assessment_id": b_assessment_id},
        ).status_code
        == 403
    )

    # Regular User accessing Admin endpoints -> 403
    assert client.get("/api/admin/models", headers=headers_a).status_code == 403
    assert client.get("/api/admin/users", headers=headers_a).status_code == 403
    assert (
        client.put(
            "/api/admin/models/1/thresholds",
            headers=headers_a,
            json={"threshold_low": 0.25, "threshold_high": 0.65},
        ).status_code
        == 403
    )


# ---------------------------------------------------------------------------
# 7. Admin Threshold Update on Validation Set + Audit Log
# ---------------------------------------------------------------------------

def test_admin_threshold_update_evaluates_validation_split_and_logs(test_env):
    client = test_env["client"]
    login_res = client.post("/api/auth/login", json={"email": "admin@test.vn", "password": "admin123"})
    assert login_res.status_code == 200
    admin_headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

    models_res = client.get("/api/admin/models", headers=admin_headers)
    assert models_res.status_code == 200
    models = models_res.json()["models"]
    assert len(models) == 3
    first_model_id = models[0]["model_id"]

    # Invalid threshold order -> 422
    bad_res = client.put(
        f"/api/admin/models/{first_model_id}/thresholds",
        headers=admin_headers,
        json={"threshold_low": 0.70, "threshold_high": 0.30},
    )
    assert bad_res.status_code == 422

    # Valid update -> recomputes confusion matrix ONLY on Validation split (525 samples)
    upd_res = client.put(
        f"/api/admin/models/{first_model_id}/thresholds",
        headers=admin_headers,
        json={"threshold_low": 0.28, "threshold_high": 0.65},
    )
    assert upd_res.status_code == 200, upd_res.text
    upd = upd_res.json()
    assert upd["evaluated_split"] == "validation_only"
    assert upd["validation_sample_count"] == 525
    cm = upd["confusion_matrix"]
    assert cm["tp"] + cm["fp"] + cm["tn"] + cm["fn"] == 525
    assert 0.0 <= upd["validation_metrics"]["recall"] <= 1.0
    assert 0.0 <= upd["validation_metrics"]["f2"] <= 1.0
    assert upd["audit_logged"] is True

    # Verify history log endpoint
    hist_res = client.get(
        f"/api/admin/models/{first_model_id}/threshold-history",
        headers=admin_headers,
    )
    assert hist_res.status_code == 200
    history = hist_res.json()
    assert len(history) == 1
    assert history[0]["new_threshold_low"] == 0.28
    assert history[0]["new_threshold_high"] == 0.65


# ---------------------------------------------------------------------------
# 8. Missing Model Artifact Graceful Error Handling (503)
# ---------------------------------------------------------------------------

def test_missing_model_artifact_returns_503_gracefully(test_env):
    client = test_env["client"]
    reg = _register_and_login(client, "nomodel@test.vn")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}

    empty_dir = test_env["tmp_path"] / "empty_artifacts"
    empty_dir.mkdir(parents=True, exist_ok=True)
    broken_engine = HealthAIMLEngine(
        artifacts_dir=empty_dir,
        threshold_log_path=test_env["tmp_path"] / "broken_log.jsonl",
    )
    app.dependency_overrides[get_ml_engine] = lambda: broken_engine

    res_assess = client.post(
        "/api/assessments",
        headers=headers,
        json={"metrics": {"SYS_BP": 122.0, "DIA_BP": 78.0}},
    )
    assert res_assess.status_code == 503

    res_whatif = client.post(
        "/api/ml/what-if",
        headers=headers,
        json={"disease_type": "Cardiovascular"},
    )
    assert res_whatif.status_code == 503



# ---------------------------------------------------------------------------
# 9. Admin Overview, User Lock/Role & Static SPA Serving
# ---------------------------------------------------------------------------

def test_admin_overview_user_management_and_static_spa(test_env):
    client = test_env["client"]
    reg = _register_and_login(client, "managed@test.vn")
    managed_uid = reg["user"]["user_id"]

    admin_login = client.post("/api/auth/login", json={"email": "admin@test.vn", "password": "admin123"})
    assert admin_login.status_code == 200
    admin_headers = {"Authorization": f"Bearer {admin_login.json()['access_token']}"}

    ov_res = client.get("/api/admin/overview", headers=admin_headers)
    assert ov_res.status_code == 200
    ov = ov_res.json()
    assert ov["total_users"] >= 2
    assert ov["active_models_count"] == 3

    # Lock managed user -> 200 and blocks their token
    lock_res = client.put(
        f"/api/admin/users/{managed_uid}",
        headers=admin_headers,
        json={"status": "Khóa"},
    )
    assert lock_res.status_code == 200
    assert lock_res.json()["status"] == "Khóa"
    assert (
        client.get("/api/auth/me", headers={"Authorization": f"Bearer {reg['access_token']}"}).status_code
        == 401
    )

    # Static SPA routes return 200 OK
    assert client.get("/").status_code == 200
    assert client.get("/static/style.css").status_code == 200
    assert client.get("/static/app.js").status_code == 200



# ---------------------------------------------------------------------------
# 10. Hotfix Verifications: Strict Creatinine Unit, SHAP Additivity, Secret Key
# ---------------------------------------------------------------------------

def test_strict_creatinine_unit_validation(test_env):
    # Direct unit test: unsupported unit must raise ValueError (no >15 heuristic)
    with pytest.raises(ValueError):
        calculate_egfr_ckd_epi_2021(creatinine=90.0, age=45, gender="Male", unit="mmol/L")
    with pytest.raises(ValueError):
        calculate_egfr_ckd_epi_2021(creatinine=1.0, age=45, gender="Male", unit="g/L")

    # Case-insensitive valid units accepted
    val_mg = calculate_egfr_ckd_epi_2021(creatinine=1.0, age=45, gender="Male", unit="MG/DL")
    val_umol = calculate_egfr_ckd_epi_2021(creatinine=88.4, age=45, gender="Male", unit="UMOL/L")
    assert val_mg == pytest.approx(val_umol, abs=0.05)

    # API returns HTTP 422 on invalid creatinine_unit
    client = test_env["client"]
    reg = _register_and_login(client, "unitcheck@test.vn")
    headers = {"Authorization": f"Bearer {reg['access_token']}"}
    res_bad = client.post(
        "/api/assessments",
        headers=headers,
        json={
            "creatinine_unit": "mmol/L",
            "metrics": {"SYS_BP": 120.0, "DIA_BP": 80.0, "CREATININ": 90.0},
        },
    )
    assert res_bad.status_code == 422


def test_shap_additivity_and_reference_cohort_loaded(test_env):
    import pandas as pd

    engine = test_env["ml_engine"]
    meta = engine.load_metadata()
    for disease in ("Cardiovascular", "Diabetes", "CKD"):
        ref_cohort = meta["models"][disease].get("reference_cohort", [])
        assert len(ref_cohort) == 200

        bundle = engine.get_bundle(disease)
        features = bundle["features"]
        row_dict = {f: float(ref_cohort[0][f]) for f in features}
        pred = engine.predict_disease(disease, row_dict)

        shap_items = pred["shap_explanations"]
        shap_meta = pred["shap_meta"]
        sum_raw = sum(item["raw_shap_value"] for item in shap_items)
        assert shap_meta["base_value"] + sum_raw == pytest.approx(shap_meta["raw_margin"], abs=1e-3)

        # Verify against base tree estimator's true native margin/output
        x_df = pd.DataFrame([row_dict])[features]
        base_tree, _ = engine._get_tree_and_calibrator(bundle)
        if disease == "Cardiovascular":
            true_margin = float(base_tree.predict(x_df, output_margin=True)[0])
        elif disease == "Diabetes":
            true_margin = float(base_tree.predict(x_df, raw_score=True)[0])
        else:
            true_margin = float(base_tree.predict_proba(x_df)[0, 1])
        assert shap_meta["raw_margin"] == pytest.approx(true_margin, abs=1e-3)


def test_secret_key_not_hardcoded_and_gitignored(tmp_path: Path):
    from app.main import SECRET_KEY, _load_or_create_secret_key

    assert SECRET_KEY != "healthai-hmac-sha256-secret-key-2026"
    assert len(SECRET_KEY) >= 32

    # Auto-generation into a fresh file produces a 64-char hex (256-bit) key and persists it
    key_file = tmp_path / ".secret_key"
    old_env = os.environ.pop("HEALTHAI_SECRET_KEY", None)
    try:
        k1 = _load_or_create_secret_key(secret_file=key_file)
        k2 = _load_or_create_secret_key(secret_file=key_file)
        assert len(k1) == 64
        assert k1 == k2
        assert key_file.exists()
    finally:
        if old_env is not None:
            os.environ["HEALTHAI_SECRET_KEY"] = old_env

    gitignore_text = (BASE_DIR / ".gitignore").read_text(encoding="utf-8")
    assert ".secret_key" in gitignore_text
