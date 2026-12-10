"""
HealthAI ML Training & Calibration Pipeline
Generates clinically grounded synthetic cohorts (3,500 samples/disease),
performs Stratified 70/15/15 Train/Val/Test split, trains & calibrates:
  - Cardiovascular: XGBClassifier + CalibratedClassifierCV
  - Diabetes:       LGBMClassifier + CalibratedClassifierCV
  - CKD:            RandomForestClassifier + CalibratedClassifierCV
Computes quantiles (Q10..Q90), dual risk thresholds (t_low, t_high),
Test evaluation metrics, and Fairness Audit (Recall by Gender & Age Group).
Saves .joblib artifacts and metadata.json into artifacts/ and updates MLModels in healthai.db.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    fbeta_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sqlalchemy import select
from xgboost import XGBClassifier

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from app.database import MLModel, SessionLocal, seed_database, utc_now_iso

ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

N_SAMPLES_PER_DISEASE = 3500

FEATURE_INDICATOR_MAP: Dict[str, str | None] = {
    "AGE": None,
    "GENDER_MALE": None,
    "BMI": "BMI",
    "SYS_BP": "SYS_BP",
    "DIA_BP": "DIA_BP",
    "PULSE": "PULSE",
    "GLUCOSE": "GLUCOSE",
    "HBA1C": "HBA1C",
    "CHOLESTEROL": "CHOLESTEROL",
    "TRIGLYCERIDE": "TRIGLYCERIDE",
    "CREATININ": "CREATININ",
    "ALBUMIN_ACR": "ALBUMIN_ACR",
    "BUN": "BUN",
    "EGFR": "EGFR",
    "SMOKING_CODE": None,
    "ALCOHOL_CODE": None,
    "ACTIVITY_CODE": None,
    "SLEEP_HOURS": None,
    "FAMILY_HISTORY_CARDIO": None,
    "FAMILY_HISTORY_DIABETES": None,
}

NON_MODIFIABLE_FEATURES = {
    "AGE",
    "GENDER_MALE",
    "FAMILY_HISTORY_CARDIO",
    "FAMILY_HISTORY_DIABETES",
}

DISEASE_FEATURES: Dict[str, List[str]] = {
    "Cardiovascular": [
        "AGE",
        "GENDER_MALE",
        "BMI",
        "SYS_BP",
        "DIA_BP",
        "PULSE",
        "CHOLESTEROL",
        "TRIGLYCERIDE",
        "GLUCOSE",
        "HBA1C",
        "EGFR",
        "SMOKING_CODE",
        "ALCOHOL_CODE",
        "ACTIVITY_CODE",
        "SLEEP_HOURS",
        "FAMILY_HISTORY_CARDIO",
    ],
    "Diabetes": [
        "AGE",
        "GENDER_MALE",
        "BMI",
        "GLUCOSE",
        "HBA1C",
        "TRIGLYCERIDE",
        "CHOLESTEROL",
        "SYS_BP",
        "ACTIVITY_CODE",
        "SLEEP_HOURS",
        "FAMILY_HISTORY_DIABETES",
    ],
    "CKD": [
        "AGE",
        "GENDER_MALE",
        "BMI",
        "SYS_BP",
        "DIA_BP",
        "GLUCOSE",
        "HBA1C",
        "CREATININ",
        "ALBUMIN_ACR",
        "BUN",
        "EGFR",
        "SMOKING_CODE",
    ],
}


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x, -30.0, 30.0)))


def generate_clinical_cohort(n_samples: int, seed: int) -> pd.DataFrame:
    """Generate physiologically correlated synthetic clinical observations."""
    rng = np.random.default_rng(seed)

    age = np.clip(rng.normal(49.0, 14.5, n_samples), 20.0, 84.0).round(1)
    gender_male = rng.binomial(1, 0.51, n_samples).astype(float)

    # Lifestyle & family history
    activity_code = rng.choice([0.0, 1.0, 2.0], size=n_samples, p=[0.32, 0.45, 0.23])
    smoking_probs = np.where(gender_male == 1, 0.35, 0.08)
    smoking_flag = rng.binomial(1, smoking_probs, n_samples)
    smoking_code = np.where(
        smoking_flag == 1,
        rng.choice([1.0, 2.0], size=n_samples, p=[0.45, 0.55]),
        0.0,
    )
    alcohol_code = np.where(
        gender_male == 1,
        rng.choice([0.0, 1.0, 2.0], size=n_samples, p=[0.35, 0.47, 0.18]),
        rng.choice([0.0, 1.0, 2.0], size=n_samples, p=[0.72, 0.24, 0.04]),
    )
    sleep_hours = np.clip(rng.normal(6.8 - 0.15 * (age > 55), 1.05, n_samples), 4.0, 10.0).round(1)
    fam_cardio = rng.binomial(1, 0.26, n_samples).astype(float)
    fam_diabetes = rng.binomial(1, 0.28, n_samples).astype(float)

    # Latent metabolic syndrome burden
    metabolic_load = rng.normal(0.0, 1.0, n_samples) + 0.35 * (1.0 - activity_code)

    # Anthropometrics
    bmi = np.clip(
        23.6 + 0.045 * (age - 40.0) + 1.4 * metabolic_load + rng.normal(0.0, 2.3, n_samples),
        15.5,
        44.0,
    ).round(2)

    # Hemodynamics
    sys_bp = np.clip(
        114.0
        + 0.42 * (age - 35.0)
        + 1.35 * (bmi - 23.0)
        + 4.5 * (smoking_code == 2)
        + 3.0 * metabolic_load
        + rng.normal(0.0, 9.5, n_samples),
        85.0,
        215.0,
    ).round(1)
    dia_bp = np.clip(
        0.48 * sys_bp + 17.0 + 0.4 * (bmi - 23.0) + rng.normal(0.0, 5.5, n_samples),
        52.0,
        130.0,
    ).round(1)
    pulse = np.clip(
        73.0 - 3.5 * activity_code + 0.45 * (bmi - 23.0) + 0.08 * (sys_bp - 120.0) + rng.normal(0.0, 8.0, n_samples),
        48.0,
        128.0,
    ).round(0)

    # Glycemic markers (mmol/L and %)
    glucose = np.clip(
        5.05
        + 0.025 * (age - 40.0)
        + 0.14 * (bmi - 23.0)
        + 0.65 * fam_diabetes
        + 0.65 * np.maximum(metabolic_load, 0.0)
        + rng.normal(0.0, 0.72, n_samples),
        3.3,
        17.5,
    ).round(2)
    hba1c = np.clip(
        3.45 + 0.44 * glucose + 0.25 * fam_diabetes + rng.normal(0.0, 0.32, n_samples),
        3.8,
        13.5,
    ).round(2)

    # Lipid panel (mmol/L)
    cholesterol = np.clip(
        4.65
        + 0.018 * (age - 40.0)
        + 0.08 * (bmi - 23.0)
        + 0.32 * metabolic_load
        + rng.normal(0.0, 0.68, n_samples),
        2.6,
        10.2,
    ).round(2)
    triglyceride = np.clip(
        1.25
        + 0.09 * (bmi - 23.0)
        + 0.22 * np.maximum(glucose - 5.2, 0.0)
        + 0.28 * alcohol_code
        + 0.35 * np.maximum(metabolic_load, 0.0)
        + rng.normal(0.0, 0.45, n_samples),
        0.4,
        8.5,
    ).round(2)

    # Renal panel (Creatinine umol/L, eGFR mL/min/1.73m2, ACR mg/g, BUN mmol/L)
    renal_susceptibility = rng.normal(0.0, 1.0, n_samples)
    creatinin_base = np.where(gender_male == 1, 84.0, 68.0)
    creatinin = np.clip(
        creatinin_base
        + 0.48 * np.maximum(age - 45.0, 0.0)
        + 0.32 * np.maximum(sys_bp - 130.0, 0.0)
        + 4.5 * np.maximum(hba1c - 6.0, 0.0)
        + 18.0 * np.maximum(renal_susceptibility, 0.0)
        + rng.normal(0.0, 10.5, n_samples),
        42.0,
        360.0,
    ).round(1)

    # Simplified CKD-EPI inspired inverse relationship + measurement variance
    scr_mg_dl = creatinin / 88.4
    k = np.where(gender_male == 1, 0.9, 0.7)
    alpha = np.where(gender_male == 1, -0.302, -0.241)
    min_ratio = np.minimum(scr_mg_dl / k, 1.0)
    max_ratio = np.maximum(scr_mg_dl / k, 1.0)
    egfr_raw = (
        142.0
        * (min_ratio ** alpha)
        * (max_ratio ** -1.200)
        * (0.9938 ** age)
        * np.where(gender_male == 1, 1.0, 1.012)
    )
    egfr = np.clip(egfr_raw + rng.normal(0.0, 4.5, n_samples), 10.0, 138.0).round(1)

    albumin_acr = np.clip(
        10.0
        + 0.42 * np.maximum(sys_bp - 125.0, 0.0)
        + 9.5 * np.maximum(hba1c - 5.8, 0.0)
        + 0.45 * np.maximum(creatinin - 95.0, 0.0)
        + 16.0 * np.maximum(renal_susceptibility, 0.0)
        + rng.exponential(6.5, n_samples),
        1.5,
        550.0,
    ).round(1)

    bun = np.clip(
        3.6
        + 0.035 * (creatinin - 70.0)
        + 0.025 * np.maximum(age - 45.0, 0.0)
        + rng.normal(0.0, 0.85, n_samples),
        1.8,
        26.0,
    ).round(2)

    return pd.DataFrame(
        {
            "AGE": age,
            "GENDER_MALE": gender_male,
            "BMI": bmi,
            "SYS_BP": sys_bp,
            "DIA_BP": dia_bp,
            "PULSE": pulse,
            "GLUCOSE": glucose,
            "HBA1C": hba1c,
            "CHOLESTEROL": cholesterol,
            "TRIGLYCERIDE": triglyceride,
            "CREATININ": creatinin,
            "ALBUMIN_ACR": albumin_acr,
            "BUN": bun,
            "EGFR": egfr,
            "SMOKING_CODE": smoking_code,
            "ALCOHOL_CODE": alcohol_code,
            "ACTIVITY_CODE": activity_code,
            "SLEEP_HOURS": sleep_hours,
            "FAMILY_HISTORY_CARDIO": fam_cardio,
            "FAMILY_HISTORY_DIABETES": fam_diabetes,
        }
    )


def generate_disease_dataset(disease: str, n_samples: int, seed: int) -> Tuple[pd.DataFrame, np.ndarray]:
    """Generate features and clinically calibrated binary target for a given disease."""
    rng = np.random.default_rng(seed)
    df = generate_clinical_cohort(n_samples, seed=seed)

    if disease == "Cardiovascular":
        logit = (
            -2.65
            + 0.042 * (df["AGE"] - 45.0)
            + 0.28 * df["GENDER_MALE"]
            + 0.055 * (df["SYS_BP"] - 125.0)
            + 0.034 * (df["DIA_BP"] - 80.0)
            + 0.68 * (df["CHOLESTEROL"] - 5.0)
            + 0.38 * (df["TRIGLYCERIDE"] - 1.5)
            + 0.16 * (df["BMI"] - 24.0)
            + 0.45 * (df["HBA1C"] - 5.6)
            + 0.024 * np.maximum(75.0 - df["EGFR"], 0.0)
            + 0.62 * (df["SMOKING_CODE"] == 2).astype(float)
            + 0.28 * (df["SMOKING_CODE"] == 1).astype(float)
            - 0.36 * df["ACTIVITY_CODE"]
            + 0.85 * df["FAMILY_HISTORY_CARDIO"]
            + 0.28 * (df["SLEEP_HOURS"] < 5.5).astype(float)
            + rng.normal(0.0, 0.35, n_samples)
        )
    elif disease == "Diabetes":
        logit = (
            -2.55
            + 1.45 * (df["HBA1C"] - 5.8)
            + 1.05 * (df["GLUCOSE"] - 5.7)
            + 0.18 * (df["BMI"] - 24.5)
            + 0.024 * (df["AGE"] - 45.0)
            + 0.38 * (df["TRIGLYCERIDE"] - 1.6)
            + 0.020 * (df["SYS_BP"] - 125.0)
            - 0.40 * df["ACTIVITY_CODE"]
            + 0.92 * df["FAMILY_HISTORY_DIABETES"]
            + 0.32 * (df["SLEEP_HOURS"] < 5.5).astype(float)
            + rng.normal(0.0, 0.35, n_samples)
        )
    elif disease == "CKD":
        logit = (
            -2.15
            + 0.085 * (74.0 - df["EGFR"])
            + 0.044 * np.maximum(df["ALBUMIN_ACR"] - 22.0, 0.0)
            + 0.032 * (df["CREATININ"] - 88.0)
            + 0.22 * (df["BUN"] - 5.8)
            + 0.036 * (df["SYS_BP"] - 125.0)
            + 0.45 * np.maximum(df["HBA1C"] - 5.8, 0.0)
            + 0.018 * (df["AGE"] - 48.0)
            + 0.30 * (df["SMOKING_CODE"] == 2).astype(float)
            + rng.normal(0.0, 0.35, n_samples)
        )
    else:
        raise ValueError(f"Unsupported disease: {disease}")

    probs = _sigmoid(logit.to_numpy())
    y = rng.binomial(1, probs).astype(int)
    features = DISEASE_FEATURES[disease]
    return df[features].copy(), y


def find_optimal_thresholds(y_val: np.ndarray, val_probs: np.ndarray) -> Tuple[float, float, float]:
    """
    Tune thresholds on the validation set:
      - eval_threshold: maximizes F2-score (screening sensitivity priority)
      - t_low:  lower boundary for Medium risk (~88% sensitivity or eval_threshold - 0.12)
      - t_high: upper boundary for High risk (~high precision / balanced F1 region)
    """
    candidates = np.linspace(0.25, 0.70, 91)
    best_f2 = -1.0
    best_eval_t = 0.40
    for t in candidates:
        preds = (val_probs >= t).astype(int)
        score = fbeta_score(y_val, preds, beta=2.0, zero_division=0)
        if score > best_f2:
            best_f2 = score
            best_eval_t = float(t)

    # t_low: target >= 0.86 recall on validation set while staying in [0.18, 0.38]
    t_low = 0.25
    for t in np.linspace(0.38, 0.18, 41):
        rec = recall_score(y_val, (val_probs >= t).astype(int), zero_division=0)
        if rec >= 0.86:
            t_low = float(round(t, 3))
            break
    t_low = min(t_low, round(best_eval_t, 3))

    # t_high: target >= 0.78 precision on validation set while staying in [0.52, 0.78]
    t_high = 0.62
    for t in np.linspace(0.52, 0.78, 53):
        prec = precision_score(y_val, (val_probs >= t).astype(int), zero_division=0)
        if prec >= 0.78:
            t_high = float(round(t, 3))
            break

    if t_high <= t_low + 0.15:
        t_high = round(min(0.75, t_low + 0.28), 3)

    return round(best_eval_t, 3), t_low, t_high


def compute_fairness_audit(
    X_test: pd.DataFrame,
    y_test: np.ndarray,
    test_probs: np.ndarray,
    eval_threshold: float,
) -> Dict[str, Any]:
    """Compute subgroup Recall, Precision, F1, and sample counts by Gender and Age Group."""
    preds = (test_probs >= eval_threshold).astype(int)

    def _group_metrics(mask: np.ndarray) -> Dict[str, Any]:
        count = int(mask.sum())
        if count == 0:
            return {"count": 0, "positive_rate": 0.0, "recall": None, "precision": None, "f1": None}
        yt = y_test[mask]
        yp = preds[mask]
        return {
            "count": count,
            "positive_rate": round(float(yt.mean()), 4),
            "recall": round(float(recall_score(yt, yp, zero_division=0)), 4),
            "precision": round(float(precision_score(yt, yp, zero_division=0)), 4),
            "f1": round(float(f1_score(yt, yp, zero_division=0)), 4),
        }

    gender_male = X_test["GENDER_MALE"].to_numpy()
    age = X_test["AGE"].to_numpy()

    return {
        "by_gender": {
            "Male": _group_metrics(gender_male == 1.0),
            "Female": _group_metrics(gender_male == 0.0),
        },
        "by_age_group": {
            "<40": _group_metrics(age < 40.0),
            "40-59": _group_metrics((age >= 40.0) & (age < 60.0)),
            ">=60": _group_metrics(age >= 60.0),
        },
    }


def compute_feature_quantiles(X_train: pd.DataFrame) -> Dict[str, Dict[str, Any]]:
    """Compute Q10, Q25, Q50, Q75, Q90 quantiles from the training split for imputation & uncertainty."""
    quantiles_meta: Dict[str, Dict[str, Any]] = {}
    for col in X_train.columns:
        vals = X_train[col].to_numpy(dtype=float)
        q10, q25, q50, q75, q90 = np.percentile(vals, [10, 25, 50, 75, 90])
        quantiles_meta[col] = {
            "indicator_code": FEATURE_INDICATOR_MAP.get(col),
            "modifiable": col not in NON_MODIFIABLE_FEATURES,
            "quantiles": {
                "Q10": round(float(q10), 4),
                "Q25": round(float(q25), 4),
                "Q50": round(float(q50), 4),
                "Q75": round(float(q75), 4),
                "Q90": round(float(q90), 4),
            },
        }
    return quantiles_meta


def build_base_estimator(disease: str):
    if disease == "Cardiovascular":
        return XGBClassifier(
            n_estimators=220,
            max_depth=4,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.5,
            eval_metric="logloss",
            random_state=42,
            n_jobs=4,
        )
    if disease == "Diabetes":
        return LGBMClassifier(
            n_estimators=220,
            max_depth=5,
            num_leaves=24,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.85,
            reg_lambda=1.0,
            random_state=42,
            verbose=-1,
            n_jobs=4,
        )
    if disease == "CKD":
        return RandomForestClassifier(
            n_estimators=260,
            max_depth=10,
            min_samples_leaf=4,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=4,
        )
    raise ValueError(f"Unsupported disease: {disease}")


MODEL_SPECS = [
    {
        "disease": "Cardiovascular",
        "model_name": "CardioGuard XGBoost v1.0",
        "algorithm_name": "XGBClassifier + CalibratedClassifierCV (Sigmoid)",
        "version": "1.0.0",
        "filename": "cardiovascular_model.joblib",
        "seed": 101,
    },
    {
        "disease": "Diabetes",
        "model_name": "DiabeSense LightGBM v1.0",
        "algorithm_name": "LGBMClassifier + CalibratedClassifierCV (Sigmoid)",
        "version": "1.0.0",
        "filename": "diabetes_model.joblib",
        "seed": 202,
    },
    {
        "disease": "CKD",
        "model_name": "RenalShield RandomForest v1.0",
        "algorithm_name": "RandomForestClassifier + CalibratedClassifierCV (Sigmoid)",
        "version": "1.0.0",
        "filename": "ckd_model.joblib",
        "seed": 303,
    },
]


def train_all_models() -> Dict[str, Any]:
    seed_database()
    metadata: Dict[str, Any] = {
        "generated_at": utc_now_iso(),
        "samples_per_disease": N_SAMPLES_PER_DISEASE,
        "split_ratio": {"train": 0.70, "val": 0.15, "test": 0.15},
        "models": {},
    }

    trained_at = utc_now_iso()

    with SessionLocal() as db:
        for spec in MODEL_SPECS:
            disease = spec["disease"]
            X, y = generate_disease_dataset(
                disease=disease,
                n_samples=N_SAMPLES_PER_DISEASE,
                seed=spec["seed"],
            )

            # Stratified 70% Train / 15% Val / 15% Test
            X_train, X_temp, y_train, y_temp = train_test_split(
                X, y, test_size=0.30, stratify=y, random_state=42
            )
            X_val, X_test, y_val, y_test = train_test_split(
                X_temp, y_temp, test_size=0.50, stratify=y_temp, random_state=42
            )

            base_est = build_base_estimator(disease)
            tree_model = clone(base_est)
            tree_model.fit(X_train, y_train)

            calibrated_model = CalibratedClassifierCV(
                estimator=clone(base_est),
                method="sigmoid",
                cv=5,
            )
            calibrated_model.fit(X_train, y_train)

            # Validation threshold optimization
            val_probs = calibrated_model.predict_proba(X_val)[:, 1]
            eval_threshold, t_low, t_high = find_optimal_thresholds(y_val, val_probs)

            # Test evaluation
            test_probs = calibrated_model.predict_proba(X_test)[:, 1]
            test_preds = (test_probs >= eval_threshold).astype(int)

            metrics = {
                "accuracy": round(float(accuracy_score(y_test, test_preds)), 4),
                "precision": round(float(precision_score(y_test, test_preds, zero_division=0)), 4),
                "recall": round(float(recall_score(y_test, test_preds, zero_division=0)), 4),
                "f1": round(float(f1_score(y_test, test_preds, zero_division=0)), 4),
                "f2": round(float(fbeta_score(y_test, test_preds, beta=2.0, zero_division=0)), 4),
                "pr_auc": round(float(average_precision_score(y_test, test_probs)), 4),
                "brier_score": round(float(brier_score_loss(y_test, test_probs)), 4),
            }

            fairness_audit = compute_fairness_audit(X_test, y_test, test_probs, eval_threshold)
            feature_stats = compute_feature_quantiles(X_train)

            # Sample 200 real validation records for biologically correlated uncertainty imputation
            ref_n = min(200, len(X_val))
            ref_df = X_val.sample(n=ref_n, random_state=42)
            reference_cohort = [
                {col: round(float(row[col]), 4) for col in X.columns}
                for _, row in ref_df.iterrows()
            ]

            artifact_path = ARTIFACTS_DIR / spec["filename"]
            artifact_rel_path = f"artifacts/{spec['filename']}"
            bundle = {
                "disease": disease,
                "model_name": spec["model_name"],
                "algorithm_name": spec["algorithm_name"],
                "version": spec["version"],
                "features": list(X.columns),
                "calibrated_model": calibrated_model,
                "tree_model": tree_model,
                "eval_threshold": eval_threshold,
                "t_low": t_low,
                "t_high": t_high,
                "feature_stats": feature_stats,
                "reference_cohort": reference_cohort,
                "metrics": metrics,
            }
            joblib.dump(bundle, artifact_path, compress=3)

            metadata["models"][disease] = {
                "model_name": spec["model_name"],
                "algorithm_name": spec["algorithm_name"],
                "version": spec["version"],
                "artifact_path": artifact_rel_path,
                "positive_prevalence": {
                    "train": round(float(y_train.mean()), 4),
                    "val": round(float(y_val.mean()), 4),
                    "test": round(float(y_test.mean()), 4),
                },
                "features": list(X.columns),
                "feature_stats": feature_stats,
                "reference_cohort": reference_cohort,
                "thresholds": {
                    "eval_threshold": eval_threshold,
                    "t_low": t_low,
                    "t_high": t_high,
                },
                "metrics": metrics,
                "fairness_audit": fairness_audit,
            }

            # Update MLModels table in SQLite
            db_model = db.execute(
                select(MLModel).where(
                    MLModel.DiseaseType == disease,
                    MLModel.IsActive == True,
                )
            ).scalar_one_or_none()

            if db_model is None:
                db_model = MLModel(DiseaseType=disease, IsActive=True)
                db.add(db_model)

            db_model.ModelName = spec["model_name"]
            db_model.AlgorithmName = spec["algorithm_name"]
            db_model.Version = spec["version"]
            db_model.FilePath = artifact_rel_path
            db_model.Accuracy = metrics["accuracy"]
            db_model.PrecisionScore = metrics["precision"]
            db_model.RecallScore = metrics["recall"]
            db_model.F1Score = metrics["f1"]
            db_model.F2Score = metrics["f2"]
            db_model.PrAuc = metrics["pr_auc"]
            db_model.BrierScore = metrics["brier_score"]
            db_model.ThresholdLow = t_low
            db_model.ThresholdHigh = t_high
            db_model.TrainedDate = trained_at

            print(
                f"[{disease}] Acc={metrics['accuracy']:.4f} | Prec={metrics['precision']:.4f} | "
                f"Rec={metrics['recall']:.4f} | F1={metrics['f1']:.4f} | F2={metrics['f2']:.4f} | "
                f"PR-AUC={metrics['pr_auc']:.4f} | Brier={metrics['brier_score']:.4f} | "
                f"Thresholds=(low={t_low}, high={t_high})"
            )

        db.commit()

    meta_path = ARTIFACTS_DIR / "metadata.json"
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(metadata, f, ensure_ascii=False, indent=2)

    print(f"\nSaved metadata to: {meta_path}")
    return metadata


if __name__ == "__main__":
    train_all_models()
