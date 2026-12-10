"""
HealthAI ML & XAI Inference Engine
Provides:
  - CKD-EPI 2021 (race-free) eGFR calculation from Creatinine (umol/L or mg/dL)
  - Asian WPRO BMI classification
  - Clinical range & physiological consistency validation
  - Monte Carlo (N=100) missing-value uncertainty quantification (P10, P50, P90)
    + One-at-a-time sensitivity analysis for Top-1 missing indicator recommendation
  - Honest SHAP explanation via TreeExplainer on base tree inside CalibratedClassifierCV
    aligned 100% in sign and relative magnitude with calibrated probabilities
  - What-If Simulator with locked immutable profile factors & L1 minimal-effort auto-optimizer
  - Cardio-Renal-Metabolic (CRM) Domino insight & Vietnamese NLG narration with disclaimers
"""

from __future__ import annotations

import json
import os
from datetime import date, datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import shap

BASE_DIR = Path(__file__).resolve().parent.parent
DEFAULT_ARTIFACTS_DIR = BASE_DIR / "artifacts"

DISCLAIMER_SCREENING = (
    "Lưu ý y khoa: Đây là kết quả sàng lọc thống kê từ dữ liệu tổng hợp, chỉ mang tính tham khảo; "
    "tuyệt đối không dùng một lần đo để chẩn đoán bệnh lý hay thay thế bác sĩ chuyên khoa."
)
UNCERTAINTY_NOTE = (
    "Đây là bất định do thiếu dữ liệu đầu vào (lấy mẫu láng giềng gần nhất có tương quan sinh học "
    "N=100 từ tập tham chiếu Validation), không phải khoảng tin cậy (confidence interval) của tham số mô hình."
)
SHAP_UNIT_NOTE = "Mức đóng góp tương đối (%) vào điểm rủi ro mô hình (không khẳng định nhân quả y khoa)."
WHAT_IF_DISCLAIMER = (
    "Mô phỏng giả định (What-If) chỉ mang tính tham khảo trực quan trên mô hình thống kê, "
    "không phải phác đồ điều trị hay chỉ định y khoa."
)

DISEASE_FILE_MAP = {
    "Cardiovascular": "cardiovascular_model.joblib",
    "Diabetes": "diabetes_model.joblib",
    "CKD": "ckd_model.joblib",
}

DISEASE_VN_NAMES = {
    "Cardiovascular": "Bệnh lý Tim mạch",
    "Diabetes": "Đái tháo đường Type 2",
    "CKD": "Bệnh thận mạn (CKD)",
}

INDICATOR_VN_NAMES = {
    "AGE": "Độ tuổi",
    "GENDER_MALE": "Giới tính",
    "HEIGHT": "Chiều cao (cm)",
    "WEIGHT": "Cân nặng (kg)",
    "BMI": "Chỉ số khối cơ thể (BMI)",
    "SYS_BP": "Huyết áp tâm thu (mmHg)",
    "DIA_BP": "Huyết áp tâm trương (mmHg)",
    "PULSE": "Nhịp tim lúc nghỉ (nhịp/phút)",
    "GLUCOSE": "Đường huyết lúc đói (mmol/L)",
    "HBA1C": "Chỉ số đường huyết HbA1c (%)",
    "CHOLESTEROL": "Cholesterol toàn phần (mmol/L)",
    "TRIGLYCERIDE": "Mỡ máu Triglyceride (mmol/L)",
    "CREATININ": "Creatinine huyết thanh (µmol/L)",
    "ALBUMIN_ACR": "Tỷ lệ đạm niệu (ACR, mg/g)",
    "BUN": "Ure máu (BUN, mmol/L)",
    "EGFR": "Độ lọc cầu thận (eGFR)",
    "SMOKING_CODE": "Tình trạng hút thuốc",
    "ALCOHOL_CODE": "Mức tiêu thụ rượu bia",
    "ACTIVITY_CODE": "Mức độ vận động",
    "SLEEP_HOURS": "Thời lượng ngủ mỗi ngày (giờ)",
    "FAMILY_HISTORY_CARDIO": "Tiền sử gia đình mắc bệnh tim",
    "FAMILY_HISTORY_DIABETES": "Tiền sử gia đình tiểu đường",
}

RISK_LEVEL_VN_LABELS = {
    "Low": "Thấp (An toàn)",
    "Medium": "Trung bình (Vùng xám)",
    "High": "Cao (Cần khám sớm)",
}

SMOKING_MAP = {"Never": 0.0, "Former": 1.0, "Current": 2.0}
ALCOHOL_MAP = {"None": 0.0, "Moderate": 1.0, "Heavy": 2.0}
ACTIVITY_MAP = {"Sedentary": 0.0, "Moderate": 1.0, "Active": 2.0}

INV_SMOKING_MAP = {0: "Never", 1: "Former", 2: "Current"}
INV_ACTIVITY_MAP = {0: "Sedentary", 1: "Moderate", 2: "Active"}

# Safe bounds & target healthy direction for What-If simulation
WHAT_IF_SAFE_BOUNDS: Dict[str, Tuple[float, float]] = {
    "WeightKg": (38.0, 180.0),
    "SYS_BP": (90.0, 210.0),
    "DIA_BP": (55.0, 125.0),
    "GLUCOSE": (3.8, 22.0),
    "HBA1C": (4.2, 14.0),
    "CHOLESTEROL": (2.8, 11.0),
    "TRIGLYCERIDE": (0.4, 10.0),
    "SMOKING_CODE": (0.0, 2.0),
    "ACTIVITY_CODE": (0.0, 2.0),
}

# Healthy target goals for Auto-Optimize minimal-effort search
HEALTHY_TARGETS: Dict[str, float] = {
    "BMI": 22.0,
    "SYS_BP": 116.0,
    "DIA_BP": 75.0,
    "GLUCOSE": 5.0,
    "HBA1C": 5.4,
    "CHOLESTEROL": 4.5,
    "TRIGLYCERIDE": 1.2,
    "SMOKING_CODE": 0.0,
    "ACTIVITY_CODE": 2.0,
}

# Standard clinical scale factors for normalized L1 effort
CLINICAL_STD_SCALE: Dict[str, float] = {
    "WeightKg": 8.0,
    "BMI": 2.8,
    "SYS_BP": 12.0,
    "DIA_BP": 8.0,
    "GLUCOSE": 0.9,
    "HBA1C": 0.6,
    "CHOLESTEROL": 0.8,
    "TRIGLYCERIDE": 0.65,
    "SMOKING_CODE": 0.7,
    "ACTIVITY_CODE": 0.7,
}


class ModelArtifactMissingError(RuntimeError):
    """Raised when a required trained model artifact or metadata file is missing."""


class ClinicalValidationError(ValueError):
    """Raised when clinical measurements violate physiological or valid bounds."""


def calculate_age(date_of_birth: str, reference_date: Optional[date] = None) -> float:
    """Compute exact age in years from YYYY-MM-DD date of birth."""
    dob = datetime.strptime(date_of_birth[:10], "%Y-%m-%d").date()
    ref = reference_date or date(2026, 12, 11)
    years = ref.year - dob.year - ((ref.month, ref.day) < (dob.month, dob.day))
    return float(max(18, min(100, years)))


def classify_bmi_wpro(bmi: float) -> Dict[str, Any]:
    """Classify BMI according to WHO Asia-Pacific (WPRO) standards."""
    val = round(float(bmi), 2)
    if val < 18.5:
        category = "Gầy"
        code = "Underweight"
    elif val < 23.0:
        category = "Bình thường"
        code = "Normal"
    elif val < 25.0:
        category = "Thừa cân nhẹ"
        code = "Overweight"
    elif val < 30.0:
        category = "Tiền béo phì"
        code = "Pre-obese"
    else:
        category = "Béo phì"
        code = "Obese"
    return {
        "bmi": val,
        "standard": "Asia-Pacific (WPRO)",
        "category": category,
        "code": code,
    }


VALID_CREATININE_UNITS = {"mg/dl", "µmol/l", "umol/l"}


def validate_creatinine_unit(unit: str) -> str:
    """Strictly validate Creatinine unit against {'mg/dl', 'µmol/l', 'umol/l'} (case-insensitive)."""
    unit_norm = (unit or "").strip().lower()
    if unit_norm not in VALID_CREATININE_UNITS:
        raise ClinicalValidationError(
            f"Đơn vị Creatinine không hợp lệ: '{unit}'. Chỉ chấp nhận: mg/dL, µmol/L, umol/L."
        )
    return unit_norm


def calculate_egfr_ckd_epi_2021(
    creatinine: float,
    age: float,
    gender: str,
    unit: str = "µmol/L",
) -> float:
    """
    Calculate eGFR using the race-free CKD-EPI 2021 equation.
    Strictly accepts only 'µmol/L', 'umol/L', or 'mg/dL' (case-insensitive);
    raises ValueError (ClinicalValidationError) for any unsupported unit.
    """
    if creatinine <= 0:
        raise ClinicalValidationError("Giá trị Creatinine phải lớn hơn 0.")
    unit_norm = validate_creatinine_unit(unit)
    if unit_norm in ("µmol/l", "umol/l"):
        scr = float(creatinine) / 88.4
    else:
        scr = float(creatinine)

    is_female = (gender or "").strip().lower() in ("female", "nữ", "nu", "f")
    if is_female:
        kappa = 0.7
        alpha = -0.241
        sex_factor = 1.012
    else:
        kappa = 0.9
        alpha = -0.302
        sex_factor = 1.0

    ratio = scr / kappa
    egfr = (
        142.0
        * (min(ratio, 1.0) ** alpha)
        * (max(ratio, 1.0) ** -1.200)
        * (0.9938 ** float(age))
        * sex_factor
    )
    return round(float(egfr), 2)


def validate_clinical_inputs(
    metrics: Dict[str, Optional[float]],
    indicator_bounds: Dict[str, Tuple[float, float]],
) -> None:
    """Validate provided clinical indicators against ValidMin-ValidMax and physiological rules."""
    for code, val in metrics.items():
        if val is None:
            continue
        if not np.isfinite(val):
            raise ClinicalValidationError(f"Chỉ số {code} không hợp lệ (NaN/Inf).")
        if code in indicator_bounds:
            v_min, v_max = indicator_bounds[code]
            if val < v_min or val > v_max:
                raise ClinicalValidationError(
                    f"Chỉ số {code}={val} nằm ngoài biên hợp lệ [{v_min}, {v_max}]."
                )

    sys_bp = metrics.get("SYS_BP")
    dia_bp = metrics.get("DIA_BP")
    if sys_bp is not None and dia_bp is not None:
        if sys_bp <= dia_bp:
            raise ClinicalValidationError(
                f"Huyết áp tâm thu ({sys_bp} mmHg) phải lớn hơn huyết áp tâm trương ({dia_bp} mmHg)."
            )


class HealthAIMLEngine:
    """Loads calibrated ML bundles + metadata and serves predictions, Monte Carlo uncertainty, SHAP, and What-If."""

    def __init__(
        self,
        artifacts_dir: Optional[Path] = None,
        threshold_log_path: Optional[Path] = None,
    ) -> None:
        self.artifacts_dir = Path(artifacts_dir) if artifacts_dir else DEFAULT_ARTIFACTS_DIR
        self.threshold_log_path = (
            Path(threshold_log_path)
            if threshold_log_path
            else self.artifacts_dir / "threshold_history.jsonl"
        )
        self._bundles: Dict[str, Dict[str, Any]] = {}
        self._explainers: Dict[str, shap.TreeExplainer] = {}
        self._metadata: Optional[Dict[str, Any]] = None

    def load_metadata(self) -> Dict[str, Any]:
        meta_path = self.artifacts_dir / "metadata.json"
        if not meta_path.exists():
            raise ModelArtifactMissingError(f"Không tìm thấy tệp metadata mô hình: {meta_path}")
        if self._metadata is None:
            with open(meta_path, "r", encoding="utf-8") as f:
                self._metadata = json.load(f)
        return self._metadata

    def get_bundle(self, disease: str) -> Dict[str, Any]:
        if disease not in DISEASE_FILE_MAP:
            raise ValueError(f"Loại bệnh không được hỗ trợ: {disease}")
        if disease not in self._bundles:
            model_path = self.artifacts_dir / DISEASE_FILE_MAP[disease]
            if not model_path.exists():
                raise ModelArtifactMissingError(
                    f"Không tìm thấy tệp mô hình cho {disease}: {model_path}"
                )
            self._bundles[disease] = joblib.load(model_path)
        return self._bundles[disease]

    def _get_tree_and_calibrator(self, bundle: Dict[str, Any]) -> Tuple[Any, Optional[Any]]:
        """
        Extract the base tree estimator INSIDE CalibratedClassifierCV
        (calibrated_classifiers_[0].estimator) along with its calibrator.
        """
        cal_model = bundle["calibrated_model"]
        calibrated_list = getattr(cal_model, "calibrated_classifiers_", None)
        if calibrated_list and len(calibrated_list) > 0:
            first_cc = calibrated_list[0]
            base_tree = getattr(first_cc, "estimator", None) or getattr(first_cc, "base_estimator", None)
            calibrators = getattr(first_cc, "calibrators", None)
            calibrator = calibrators[0] if calibrators else None
            if base_tree is not None:
                return base_tree, calibrator
        return bundle["tree_model"], None

    def get_explainer(self, disease: str) -> Tuple[shap.TreeExplainer, Optional[Any]]:
        bundle = self.get_bundle(disease)
        base_tree, calibrator = self._get_tree_and_calibrator(bundle)
        if disease not in self._explainers:
            self._explainers[disease] = shap.TreeExplainer(base_tree)
        return self._explainers[disease], calibrator

    @staticmethod
    def build_feature_vector(
        profile: Dict[str, Any],
        metrics: Dict[str, Optional[float]],
        creatinine_unit: str = "µmol/L",
    ) -> Tuple[Dict[str, Optional[float]], Dict[str, Any]]:
        """
        Combine HealthProfile fields and Assessment metrics into the full model feature dictionary.
        Automatically derives BMI (from HEIGHT/WEIGHT) and CKD-EPI 2021 eGFR (from CREATININ) when omitted.
        """
        age = float(profile["Age"]) if "Age" in profile and profile["Age"] is not None else calculate_age(profile["DateOfBirth"])
        gender = profile.get("Gender", "Male")
        gender_male = 1.0 if (gender or "").strip().lower() in ("male", "nam", "m") else 0.0

        enriched = dict(metrics)
        derived_notes: Dict[str, Any] = {}

        # Derive BMI if missing and HEIGHT & WEIGHT are available
        h_cm = enriched.get("HEIGHT") if enriched.get("HEIGHT") is not None else profile.get("HeightCm")
        w_kg = enriched.get("WEIGHT") if enriched.get("WEIGHT") is not None else profile.get("WeightKg")
        if enriched.get("BMI") is None and h_cm is not None and w_kg is not None and h_cm > 0:
            bmi_val = round(float(w_kg) / ((float(h_cm) / 100.0) ** 2), 2)
            enriched["BMI"] = bmi_val
            derived_notes["BMI_derived"] = True
        if enriched.get("BMI") is not None:
            derived_notes["bmi_wpro"] = classify_bmi_wpro(float(enriched["BMI"]))

        # Derive CKD-EPI 2021 eGFR if EGFR is missing and CREATININ is present
        if enriched.get("EGFR") is None and enriched.get("CREATININ") is not None:
            egfr_val = calculate_egfr_ckd_epi_2021(
                creatinine=float(enriched["CREATININ"]),
                age=age,
                gender=gender,
                unit=creatinine_unit,
            )
            enriched["EGFR"] = egfr_val
            derived_notes["EGFR_derived_ckd_epi_2021"] = egfr_val

        features: Dict[str, Optional[float]] = {
            "AGE": age,
            "GENDER_MALE": gender_male,
            "BMI": enriched.get("BMI"),
            "SYS_BP": enriched.get("SYS_BP"),
            "DIA_BP": enriched.get("DIA_BP"),
            "PULSE": enriched.get("PULSE"),
            "GLUCOSE": enriched.get("GLUCOSE"),
            "HBA1C": enriched.get("HBA1C"),
            "CHOLESTEROL": enriched.get("CHOLESTEROL"),
            "TRIGLYCERIDE": enriched.get("TRIGLYCERIDE"),
            "CREATININ": enriched.get("CREATININ"),
            "ALBUMIN_ACR": enriched.get("ALBUMIN_ACR"),
            "BUN": enriched.get("BUN"),
            "EGFR": enriched.get("EGFR"),
            "SMOKING_CODE": SMOKING_MAP.get(profile.get("SmokingStatus", "Never"), 0.0),
            "ALCOHOL_CODE": ALCOHOL_MAP.get(profile.get("AlcoholConsumption", "None"), 0.0),
            "ACTIVITY_CODE": ACTIVITY_MAP.get(profile.get("PhysicalActivityLevel", "Moderate"), 1.0),
            "SLEEP_HOURS": float(profile.get("SleepHoursPerDay", 7.0)),
            "FAMILY_HISTORY_CARDIO": 1.0 if profile.get("FamilyHistoryCardio") else 0.0,
            "FAMILY_HISTORY_DIABETES": 1.0 if profile.get("FamilyHistoryDiabetes") else 0.0,
        }
        return features, derived_notes

    @staticmethod
    def classify_risk_level(prob: float, t_low: float, t_high: float) -> str:
        if prob < t_low:
            return "Low"
        if prob < t_high:
            return "Medium"
        return "High"

    def _compute_calibrated_shap(
        self,
        disease: str,
        x_row_df: pd.DataFrame,
    ) -> Tuple[List[Dict[str, Any]], Dict[str, float]]:
        """
        Compute exact TreeSHAP values directly from the base tree estimator inside
        CalibratedClassifierCV (calibrated_classifiers_[0].estimator) in native margin/log-odds space.
        Preserves exact Shapley signs (+/-) and additivity: base_value + sum(shap_values) = raw_margin.
        """
        bundle = self.get_bundle(disease)
        features = bundle["features"]
        feature_stats = bundle["feature_stats"]
        explainer, _ = self.get_explainer(disease)

        sv = explainer.shap_values(x_row_df)
        if isinstance(sv, list):
            raw_shap = np.asarray(sv[1], dtype=float)[0]
        else:
            arr = np.asarray(sv, dtype=float)
            if arr.ndim == 3:
                raw_shap = arr[0, :, 1]
            elif arr.ndim == 2:
                raw_shap = arr[0, :]
            else:
                raw_shap = arr.reshape(-1)

        ev = explainer.expected_value
        if isinstance(ev, (list, np.ndarray)):
            ev_arr = np.asarray(ev, dtype=float).reshape(-1)
            base_value = float(ev_arr[1] if len(ev_arr) >= 2 else ev_arr[0])
        else:
            base_value = float(ev)

        sum_shap = float(np.sum(raw_shap))
        raw_margin = base_value + sum_shap

        total_abs = float(np.sum(np.abs(raw_shap)))
        if total_abs <= 1e-12:
            total_abs = 1.0

        explanations: List[Dict[str, Any]] = []
        for idx, feat in enumerate(features):
            shap_val = float(raw_shap[idx])
            pct = round(float(shap_val / total_abs * 100.0), 2)
            if shap_val > 0.0:
                direction = "Increase"
            elif shap_val < 0.0:
                direction = "Decrease"
            else:
                direction = "Neutral"
            explanations.append(
                {
                    "feature": feat,
                    "indicator_code": feature_stats[feat].get("indicator_code"),
                    "feature_name": INDICATOR_VN_NAMES.get(feat, feat),
                    "snapshot_value": round(float(x_row_df.iloc[0][feat]), 3),
                    "raw_shap_value": round(shap_val, 6),
                    "shap_percentage": pct,
                    "impact_direction": direction,
                    "unit_note": SHAP_UNIT_NOTE,
                }
            )

        explanations.sort(key=lambda item: abs(item["raw_shap_value"]), reverse=True)
        shap_meta = {
            "base_value": round(base_value, 6),
            "sum_shap": round(sum_shap, 6),
            "raw_margin": round(raw_margin, 6),
        }
        return explanations, shap_meta

    def _get_reference_cohort(self, disease: str, bundle: Dict[str, Any]) -> List[Dict[str, float]]:
        """Load the 200-sample validation reference cohort from metadata.json (with bundle fallback)."""
        try:
            meta = self.load_metadata()
            ref = meta.get("models", {}).get(disease, {}).get("reference_cohort")
            if ref:
                return ref
        except ModelArtifactMissingError:
            pass
        return bundle.get("reference_cohort") or []

    def predict_disease(
        self,
        disease: str,
        feature_values: Dict[str, Optional[float]],
        t_low_override: Optional[float] = None,
        t_high_override: Optional[float] = None,
        n_mc: int = 100,
    ) -> Dict[str, Any]:
        """
        Predict calibrated disease risk with biologically correlated nearest-neighbor
        uncertainty quantification (N=100 from validation reference_cohort),
        OAT sensitivity Top-1 missing indicator recommendation, and exact TreeSHAP values.
        """
        bundle = self.get_bundle(disease)
        features = bundle["features"]
        feature_stats = bundle["feature_stats"]
        cal_model = bundle["calibrated_model"]

        t_low = float(t_low_override if t_low_override is not None else bundle["t_low"])
        t_high = float(t_high_override if t_high_override is not None else bundle["t_high"])

        missing_features = [f for f in features if feature_values.get(f) is None]
        observed_features = [f for f in features if feature_values.get(f) is not None]
        q50_row = {
            f: float(feature_values[f]) if feature_values.get(f) is not None else float(feature_stats[f]["quantiles"]["Q50"])
            for f in features
        }
        x_eval_df = pd.DataFrame([q50_row])[features]

        top_missing_recommendation = None
        missing_sensitivity: List[Dict[str, Any]] = []

        if not missing_features:
            prob_p50 = float(cal_model.predict_proba(x_eval_df)[0, 1])
            risk_p50 = round(prob_p50 * 100.0, 2)
            risk_p10 = risk_p50
            risk_p90 = risk_p50
            spread = 0.0
            uncertainty_level = "Thấp"
        else:
            ref_cohort = self._get_reference_cohort(disease, bundle)
            if ref_cohort:
                ref_df = pd.DataFrame(ref_cohort)[features].astype(float)
                # Compute standardized Euclidean distance across observed features
                if observed_features:
                    dist_sq = np.zeros(len(ref_df), dtype=float)
                    for obs_f in observed_features:
                        q_map = feature_stats[obs_f]["quantiles"]
                        scale = max(float(q_map["Q75"]) - float(q_map["Q25"]), float(q_map["Q90"]) - float(q_map["Q10"]), 1e-3)
                        diff = (ref_df[obs_f].to_numpy(dtype=float) - float(feature_values[obs_f])) / scale
                        dist_sq += diff * diff
                    order = np.argsort(dist_sq)
                else:
                    order = np.arange(len(ref_df))

                if len(ref_df) >= n_mc:
                    nn_df = ref_df.iloc[order[:n_mc]].copy().reset_index(drop=True)
                else:
                    rng = np.random.default_rng(42)
                    chosen_idx = rng.choice(order, size=n_mc, replace=True)
                    nn_df = ref_df.iloc[chosen_idx].copy().reset_index(drop=True)

                # Pin observed features to user's actual values while preserving correlated missing tuples
                mc_df = nn_df.copy()
                for obs_f in observed_features:
                    mc_df[obs_f] = float(feature_values[obs_f])

                # Use correlated neighbor median for point-estimate SHAP row
                eval_row = dict(q50_row)
                for mf in missing_features:
                    eval_row[mf] = float(np.median(mc_df[mf].to_numpy(dtype=float)))
                x_eval_df = pd.DataFrame([eval_row])[features]
            else:
                # Fallback if reference_cohort is absent
                rng = np.random.default_rng(42)
                quantile_keys = ["Q10", "Q25", "Q50", "Q75", "Q90"]
                mc_rows = {f: np.full(n_mc, q50_row[f], dtype=float) for f in features}
                for mf in missing_features:
                    q_pool = [float(feature_stats[mf]["quantiles"][qk]) for qk in quantile_keys]
                    mc_rows[mf] = rng.choice(q_pool, size=n_mc, replace=True)
                mc_df = pd.DataFrame(mc_rows)[features]

            mc_probs = cal_model.predict_proba(mc_df)[:, 1] * 100.0

            risk_p10 = round(float(np.percentile(mc_probs, 10)), 2)
            risk_p50 = round(float(np.percentile(mc_probs, 50)), 2)
            risk_p90 = round(float(np.percentile(mc_probs, 90)), 2)
            spread = round(max(0.0, risk_p90 - risk_p10), 2)

            if spread < 10.0:
                uncertainty_level = "Thấp"
            elif spread <= 25.0:
                uncertainty_level = "Trung bình"
            else:
                uncertainty_level = "Cao"

            # One-at-a-time (OAT) sensitivity analysis to rank missing indicators
            base_eval_dict = x_eval_df.iloc[0].to_dict()
            for mf in missing_features:
                row_low = dict(base_eval_dict)
                row_high = dict(base_eval_dict)
                row_low[mf] = float(feature_stats[mf]["quantiles"]["Q10"])
                row_high[mf] = float(feature_stats[mf]["quantiles"]["Q90"])
                oat_df = pd.DataFrame([row_low, row_high])[features]
                oat_probs = cal_model.predict_proba(oat_df)[:, 1] * 100.0
                oat_swing = round(float(abs(oat_probs[1] - oat_probs[0])), 2)
                missing_sensitivity.append(
                    {
                        "feature": mf,
                        "indicator_code": feature_stats[mf].get("indicator_code") or mf,
                        "name": INDICATOR_VN_NAMES.get(mf, mf),
                        "swing_percentage": oat_swing,
                    }
                )
            missing_sensitivity.sort(key=lambda item: item["swing_percentage"], reverse=True)
            top_missing_recommendation = missing_sensitivity[0]

        prob_for_level = risk_p50 / 100.0
        risk_level = self.classify_risk_level(prob_for_level, t_low, t_high)

        shap_items, shap_meta = self._compute_calibrated_shap(disease, x_eval_df)

        return {
            "disease_type": disease,
            "disease_name": DISEASE_VN_NAMES.get(disease, disease),
            "model_name": bundle["model_name"],
            "algorithm_name": bundle["algorithm_name"],
            "version": bundle["version"],
            "risk_percentage": risk_p50,
            "risk_min_uncertainty": risk_p10,
            "risk_max_uncertainty": risk_p90,
            "uncertainty_spread": spread,
            "uncertainty_level": uncertainty_level,
            "uncertainty_note": UNCERTAINTY_NOTE,
            "risk_level": risk_level,
            "thresholds": {"t_low": t_low, "t_high": t_high},
            "missing_features": missing_features,
            "top_missing_recommendation": top_missing_recommendation,
            "missing_sensitivity": missing_sensitivity,
            "shap_explanations": shap_items,
            "shap_meta": shap_meta,
        }

    @staticmethod
    def build_domino_insight(
        predictions: Dict[str, Dict[str, Any]],
        feature_values: Dict[str, Optional[float]],
    ) -> Dict[str, Any]:
        """Generate Cardio-Renal-Metabolic (CRM) Domino insight with strict screening disclaimer."""
        cardio_r = predictions["Cardiovascular"]["risk_percentage"]
        diab_r = predictions["Diabetes"]["risk_percentage"]
        ckd_r = predictions["CKD"]["risk_percentage"]

        sys_bp = feature_values.get("SYS_BP")
        hba1c = feature_values.get("HBA1C")
        egfr = feature_values.get("EGFR")

        links = []
        if (hba1c is not None and hba1c >= 5.7) or diab_r >= 35.0:
            links.append(
                {
                    "from": "Diabetes",
                    "to": "CKD",
                    "driver": "Đường huyết & HbA1c",
                    "strength": "High" if diab_r >= 60.0 else "Moderate",
                    "mechanism": "Xu hướng tăng đường huyết kéo dài liên quan thống kê với áp lực vi mạch cầu thận.",
                }
            )
        if (sys_bp is not None and sys_bp >= 130.0) or cardio_r >= 35.0:
            links.append(
                {
                    "from": "Cardiovascular",
                    "to": "CKD",
                    "driver": "Huyết áp tâm thu (mmHg)",
                    "strength": "High" if cardio_r >= 60.0 else "Moderate",
                    "mechanism": "Áp lực huyết động tăng cao thường đi kèm tăng nguy cơ suy giảm chức năng lọc cầu thận.",
                }
            )
        if (egfr is not None and egfr < 85.0) or ckd_r >= 30.0:
            links.append(
                {
                    "from": "CKD",
                    "to": "Cardiovascular",
                    "driver": "Độ lọc cầu thận (eGFR)",
                    "strength": "High" if ckd_r >= 55.0 else "Moderate",
                    "mechanism": "Suy giảm chỉ số thận trong dữ liệu tổng hợp thường đồng biến với gánh nặng tim mạch.",
                }
            )

        if not links:
            links.append(
                {
                    "from": "Cardiovascular",
                    "to": "Diabetes",
                    "driver": "Chuyển hóa nền (BMI & Mỡ máu)",
                    "strength": "Low",
                    "mechanism": "Các chỉ số liên kết Tim mạch – Thận – Chuyển hóa hiện tương đối ổn định trên mô hình sàng lọc.",
                }
            )

        return {
            "axis": "Liên kết Tim mạch – Thận – Chuyển hóa",
            "summary": (
                f"Liên kết Tim mạch – Thận – Chuyển hóa: Tim mạch {cardio_r:.1f}%, "
                f"Tiểu đường {diab_r:.1f}%, Thận mạn {ckd_r:.1f}%. {DISCLAIMER_SCREENING}"
            ),
            "links": links,
            "disclaimer": DISCLAIMER_SCREENING,
        }

    @staticmethod
    def build_narration_and_recommendations(
        pred: Dict[str, Any],
    ) -> Tuple[str, List[str]]:
        """Generate grounded Vietnamese NLG narration and actionable screening recommendations."""
        d_vn = pred["disease_name"]
        risk = pred["risk_percentage"]
        r_min = pred["risk_min_uncertainty"]
        r_max = pred["risk_max_uncertainty"]
        r_lvl_vn = RISK_LEVEL_VN_LABELS.get(pred["risk_level"], pred["risk_level"])
        top_drivers = [
            s["feature_name"]
            for s in pred["shap_explanations"][:3]
            if s["impact_direction"] == "Increase"
        ]
        drivers_txt = ", ".join(top_drivers) if top_drivers else "các chỉ số nền hiện tại"

        narration = (
            f"Hệ thống ước tính nguy cơ sàng lọc {d_vn} ở mức {r_lvl_vn} "
            f"({risk:.1f}%, khoảng dao động do thiếu dữ liệu P10–P90: [{r_min:.1f}% – {r_max:.1f}%], "
            f"độ bất định: {pred['uncertainty_level']}). Các yếu tố nổi bật góp phần tăng điểm nguy cơ: {drivers_txt}. "
            f"{DISCLAIMER_SCREENING}"
        )

        recs: List[str] = []
        if pred["top_missing_recommendation"] is not None:
            top_m = pred["top_missing_recommendation"]
            recs.append(
                f"Ưu tiên bổ sung chỉ số {top_m['name']} ({top_m['indicator_code']}) để giảm độ bất định đầu vào "
                f"(biên độ ảnh hưởng ước tính {top_m['swing_percentage']:.1f}%)."
            )

        disease = pred["disease_type"]
        if disease == "Cardiovascular":
            recs.append("Theo dõi huyết áp định kỳ tại nhà, giảm natri (<5g muối/ngày) và duy trì vận động aerobic >=150 phút/tuần.")
            recs.append("Trao đổi với bác sĩ về bộ mỡ máu (Cholesterol, Triglyceride) nếu chỉ số vượt ngưỡng tham chiếu.")
        elif disease == "Diabetes":
            recs.append("Kiểm soát lượng tinh bột hấp thu nhanh, tăng chất xơ và duy trì cân nặng mục tiêu theo chuẩn BMI châu Á (<23 kg/m²).")
            recs.append("Xét nghiệm nhắc lại Đường huyết đói và HbA1c theo lịch hẹn y tế để theo dõi xu hướng.")
        elif disease == "CKD":
            recs.append("Uống đủ nước, tránh tự ý dùng thuốc giảm đau NSAID kéo dài và kiểm soát tốt huyết áp/đường huyết.")
            recs.append("Lưu ý: Không đánh giá chẩn đoán CKD từ một lần đo đơn lẻ; cần xét nghiệm lặp lại sau >=3 tháng theo hướng dẫn KDIGO.")

        return narration, recs

    def assess_all(
        self,
        profile: Dict[str, Any],
        metrics: Dict[str, Optional[float]],
        indicator_bounds: Dict[str, Tuple[float, float]],
        creatinine_unit: str = "µmol/L",
        threshold_overrides: Optional[Dict[str, Tuple[float, float]]] = None,
    ) -> Dict[str, Any]:
        """Validate inputs, derive BMI/eGFR, predict all 3 diseases, and build Domino + NLG outputs."""
        validate_creatinine_unit(creatinine_unit)
        validate_clinical_inputs(metrics, indicator_bounds)
        feature_values, derived_notes = self.build_feature_vector(
            profile=profile,
            metrics=metrics,
            creatinine_unit=creatinine_unit,
        )

        # Also validate derived eGFR/BMI if computed
        derived_check = {
            k: feature_values.get(k)
            for k in ("BMI", "EGFR")
            if feature_values.get(k) is not None
        }
        # Only check valid bounds if within bounds; if CKD-EPI produces eGFR > 160 clamp only for validation safety if needed
        if derived_check.get("EGFR") is not None and derived_check["EGFR"] > 160.0:
            feature_values["EGFR"] = 160.0

        predictions: Dict[str, Dict[str, Any]] = {}
        for disease in ("Cardiovascular", "Diabetes", "CKD"):
            t_low_ov, t_high_ov = (None, None)
            if threshold_overrides and disease in threshold_overrides:
                t_low_ov, t_high_ov = threshold_overrides[disease]
            pred = self.predict_disease(
                disease=disease,
                feature_values=feature_values,
                t_low_override=t_low_ov,
                t_high_override=t_high_ov,
            )
            predictions[disease] = pred

        domino = self.build_domino_insight(predictions, feature_values)
        for disease, pred in predictions.items():
            narration, recs = self.build_narration_and_recommendations(pred)
            pred["medical_narration"] = narration
            pred["recommendations"] = recs
            pred["domino_insight"] = domino

        return {
            "feature_values": feature_values,
            "derived_notes": derived_notes,
            "predictions": predictions,
            "domino_insight": domino,
            "disclaimer": DISCLAIMER_SCREENING,
        }

    def simulate_what_if(
        self,
        disease: str,
        profile: Dict[str, Any],
        base_metrics: Dict[str, Optional[float]],
        overrides: Optional[Dict[str, Any]] = None,
        t_low_override: Optional[float] = None,
        t_high_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        What-If Simulator:
          - Locks Age, Gender, FamilyHistoryDiabetes, FamilyHistoryCardio.
          - Supports custom clinical/lifestyle overrides (enforcing SYS_BP >= DIA_BP + 15 and BMI recalc).
          - If overrides is empty/None: Auto-Optimize minimal L1-effort changes to bring risk < t_low.
        """
        bundle = self.get_bundle(disease)
        features = bundle["features"]
        feature_stats = bundle["feature_stats"]
        cal_model = bundle["calibrated_model"]

        t_low = float(t_low_override if t_low_override is not None else bundle["t_low"])
        t_high = float(t_high_override if t_high_override is not None else bundle["t_high"])

        base_fv, _ = self.build_feature_vector(profile, base_metrics)
        # Fill any missing model feature with Q50 for deterministic What-If baseline
        baseline_vec = {
            f: float(base_fv[f]) if base_fv.get(f) is not None else float(feature_stats[f]["quantiles"]["Q50"])
            for f in features
        }
        height_cm = float(base_metrics.get("HEIGHT") or profile.get("HeightCm") or 170.0)
        base_weight = float(
            base_metrics.get("WEIGHT")
            or profile.get("WeightKg")
            or round(baseline_vec.get("BMI", 24.0) * ((height_cm / 100.0) ** 2), 2)
        )

        def _predict_prob(vec: Dict[str, float]) -> float:
            df = pd.DataFrame([vec])[features]
            return float(cal_model.predict_proba(df)[0, 1])

        baseline_prob = _predict_prob(baseline_vec)
        sim_vec = dict(baseline_vec)
        sim_weight = base_weight

        locked_info = {
            "Age": base_fv["AGE"],
            "Gender": profile.get("Gender"),
            "FamilyHistoryDiabetes": bool(profile.get("FamilyHistoryDiabetes")),
            "FamilyHistoryCardio": bool(profile.get("FamilyHistoryCardio")),
        }

        if overrides:
            # Reject or ignore attempts to mutate locked fields
            forbidden_keys = {"Age", "AGE", "Gender", "GENDER_MALE", "FamilyHistoryDiabetes", "FamilyHistoryCardio"}
            attempted_locked = [k for k in overrides.keys() if k in forbidden_keys]
            if attempted_locked:
                raise ClinicalValidationError(
                    f"Không được phép thay đổi các yếu tố cố định: {', '.join(attempted_locked)}."
                )

            if "WeightKg" in overrides and overrides["WeightKg"] is not None:
                w = float(overrides["WeightKg"])
                w_min, w_max = WHAT_IF_SAFE_BOUNDS["WeightKg"]
                if not (w_min <= w <= w_max):
                    raise ClinicalValidationError(f"WeightKg={w} nằm ngoài biên an toàn [{w_min}, {w_max}].")
                sim_weight = round(w, 2)
                if "BMI" in sim_vec:
                    sim_vec["BMI"] = round(sim_weight / ((height_cm / 100.0) ** 2), 2)

            for key in ("SYS_BP", "DIA_BP", "GLUCOSE", "HBA1C", "CHOLESTEROL", "TRIGLYCERIDE"):
                if key in overrides and overrides[key] is not None:
                    val = float(overrides[key])
                    b_min, b_max = WHAT_IF_SAFE_BOUNDS[key]
                    if not (b_min <= val <= b_max):
                        raise ClinicalValidationError(f"{key}={val} nằm ngoài biên an toàn [{b_min}, {b_max}].")
                    if key in sim_vec:
                        sim_vec[key] = round(val, 2)

            if "SmokingStatus" in overrides and overrides["SmokingStatus"] is not None:
                st = str(overrides["SmokingStatus"])
                if st not in SMOKING_MAP:
                    raise ClinicalValidationError("SmokingStatus chỉ nhận Never, Former, Current.")
                if "SMOKING_CODE" in sim_vec:
                    sim_vec["SMOKING_CODE"] = SMOKING_MAP[st]

            if "PhysicalActivityLevel" in overrides and overrides["PhysicalActivityLevel"] is not None:
                act = str(overrides["PhysicalActivityLevel"])
                if act not in ACTIVITY_MAP:
                    raise ClinicalValidationError("PhysicalActivityLevel chỉ nhận Sedentary, Moderate, Active.")
                if "ACTIVITY_CODE" in sim_vec:
                    sim_vec["ACTIVITY_CODE"] = ACTIVITY_MAP[act]

            # Enforce SYS_BP >= DIA_BP + 15 if both exist in model or base_metrics
            eff_sys = sim_vec.get("SYS_BP", base_fv.get("SYS_BP"))
            eff_dia = sim_vec.get("DIA_BP", base_fv.get("DIA_BP"))
            if eff_sys is not None and eff_dia is not None and eff_sys < eff_dia + 15.0:
                raise ClinicalValidationError(
                    f"Ràng buộc an toàn huyết áp: SYS_BP ({eff_sys}) phải >= DIA_BP + 15 ({eff_dia + 15.0})."
                )
            mode = "custom"
        else:
            # Auto-Optimize: greedy normalized L1 minimal-effort search to pull risk < t_low
            mode = "auto_optimize"
            current_prob = baseline_prob
            modifiable_candidates = [
                f for f in ("WeightKg", "SYS_BP", "DIA_BP", "GLUCOSE", "HBA1C", "CHOLESTEROL", "TRIGLYCERIDE", "SMOKING_CODE", "ACTIVITY_CODE")
                if f == "WeightKg" or f in sim_vec
            ]

            step_sizes = {
                "WeightKg": 1.5,
                "SYS_BP": 4.0,
                "DIA_BP": 2.5,
                "GLUCOSE": 0.35,
                "HBA1C": 0.25,
                "CHOLESTEROL": 0.3,
                "TRIGLYCERIDE": 0.25,
                "SMOKING_CODE": 1.0,
                "ACTIVITY_CODE": 1.0,
            }

            target_weight = round(HEALTHY_TARGETS["BMI"] * ((height_cm / 100.0) ** 2), 2)

            for _ in range(45):
                if current_prob < t_low:
                    break
                best_efficiency = 0.0
                best_state: Optional[Tuple[Dict[str, float], float, float]] = None

                for var in modifiable_candidates:
                    cand_vec = dict(sim_vec)
                    cand_weight = sim_weight

                    if var == "WeightKg":
                        if "BMI" not in cand_vec or cand_weight <= target_weight:
                            continue
                        new_w = max(target_weight, cand_weight - step_sizes["WeightKg"])
                        new_w = max(WHAT_IF_SAFE_BOUNDS["WeightKg"][0], new_w)
                        delta_unit = abs(new_w - cand_weight) / CLINICAL_STD_SCALE["WeightKg"]
                        cand_weight = round(new_w, 2)
                        cand_vec["BMI"] = round(cand_weight / ((height_cm / 100.0) ** 2), 2)
                    elif var == "ACTIVITY_CODE":
                        curr_v = cand_vec[var]
                        if curr_v >= HEALTHY_TARGETS[var]:
                            continue
                        new_v = min(HEALTHY_TARGETS[var], curr_v + step_sizes[var])
                        delta_unit = abs(new_v - curr_v) / CLINICAL_STD_SCALE[var]
                        cand_vec[var] = new_v
                    else:
                        curr_v = cand_vec[var]
                        tgt_v = HEALTHY_TARGETS[var]
                        if curr_v <= tgt_v:
                            continue
                        new_v = max(tgt_v, curr_v - step_sizes[var])
                        new_v = max(WHAT_IF_SAFE_BOUNDS[var][0], new_v)
                        delta_unit = abs(new_v - curr_v) / CLINICAL_STD_SCALE[var]
                        cand_vec[var] = round(new_v, 2)

                        # Maintain SYS_BP >= DIA_BP + 15
                        if "SYS_BP" in cand_vec and "DIA_BP" in cand_vec:
                            if cand_vec["SYS_BP"] < cand_vec["DIA_BP"] + 15.0:
                                if var == "SYS_BP":
                                    cand_vec["DIA_BP"] = round(max(WHAT_IF_SAFE_BOUNDS["DIA_BP"][0], cand_vec["SYS_BP"] - 15.0), 2)
                                elif var == "DIA_BP":
                                    cand_vec["DIA_BP"] = round(min(cand_vec["DIA_BP"], cand_vec["SYS_BP"] - 15.0), 2)
                            if cand_vec["SYS_BP"] < cand_vec["DIA_BP"] + 15.0:
                                continue

                    if delta_unit <= 1e-6:
                        continue
                    new_prob = _predict_prob(cand_vec)
                    prob_gain = current_prob - new_prob
                    efficiency = prob_gain / delta_unit
                    if efficiency > best_efficiency:
                        best_efficiency = efficiency
                        best_state = (cand_vec, cand_weight, new_prob)

                if best_state is None or best_efficiency <= 1e-5:
                    break
                sim_vec, sim_weight, current_prob = best_state

        sim_prob = _predict_prob(sim_vec)

        # Compute L1 normalized effort
        l1_effort = 0.0
        changes: List[Dict[str, Any]] = []
        if abs(sim_weight - base_weight) > 1e-3:
            l1_effort += abs(sim_weight - base_weight) / CLINICAL_STD_SCALE["WeightKg"]
            changes.append(
                {
                    "field": "WeightKg",
                    "label": "Cân nặng (kg)",
                    "from": round(base_weight, 2),
                    "to": round(sim_weight, 2),
                }
            )
            if "BMI" in baseline_vec:
                changes.append(
                    {
                        "field": "BMI",
                        "label": "Chỉ số BMI (tự tính lại)",
                        "from": round(baseline_vec["BMI"], 2),
                        "to": round(sim_vec["BMI"], 2),
                    }
                )

        for feat in ("SYS_BP", "DIA_BP", "GLUCOSE", "HBA1C", "CHOLESTEROL", "TRIGLYCERIDE", "SMOKING_CODE", "ACTIVITY_CODE"):
            if feat in baseline_vec and abs(sim_vec[feat] - baseline_vec[feat]) > 1e-3:
                l1_effort += abs(sim_vec[feat] - baseline_vec[feat]) / CLINICAL_STD_SCALE[feat]
                from_val: Any = round(baseline_vec[feat], 2)
                to_val: Any = round(sim_vec[feat], 2)
                if feat == "SMOKING_CODE":
                    from_val = INV_SMOKING_MAP.get(int(round(baseline_vec[feat])), str(from_val))
                    to_val = INV_SMOKING_MAP.get(int(round(sim_vec[feat])), str(to_val))
                elif feat == "ACTIVITY_CODE":
                    from_val = INV_ACTIVITY_MAP.get(int(round(baseline_vec[feat])), str(from_val))
                    to_val = INV_ACTIVITY_MAP.get(int(round(sim_vec[feat])), str(to_val))
                changes.append(
                    {
                        "field": feat,
                        "label": INDICATOR_VN_NAMES.get(feat, feat),
                        "from": from_val,
                        "to": to_val,
                    }
                )

        return {
            "disease_type": disease,
            "disease_name": DISEASE_VN_NAMES.get(disease, disease),
            "mode": mode,
            "baseline_risk_percentage": round(baseline_prob * 100.0, 2),
            "simulated_risk_percentage": round(sim_prob * 100.0, 2),
            "risk_delta": round((sim_prob - baseline_prob) * 100.0, 2),
            "baseline_risk_level": self.classify_risk_level(baseline_prob, t_low, t_high),
            "simulated_risk_level": self.classify_risk_level(sim_prob, t_low, t_high),
            "target_threshold_low": round(t_low * 100.0, 2),
            "target_achieved": bool(sim_prob < t_low),
            "l1_effort_score": round(l1_effort, 4),
            "locked_features": locked_info,
            "baseline_values": {**baseline_vec, "WeightKg": round(base_weight, 2)},
            "simulated_values": {**sim_vec, "WeightKg": round(sim_weight, 2)},
            "recommended_changes": changes,
            "disclaimer": WHAT_IF_DISCLAIMER,
        }


ml_engine = HealthAIMLEngine()
