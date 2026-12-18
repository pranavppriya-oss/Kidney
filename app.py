"""Streamlit clinical screening app for Chronic Kidney Disease (CKD)."""

from __future__ import annotations

import io
import json
import re
from pathlib import Path
from typing import Any

import altair as alt
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(
    page_title="RenalScope | CKD Risk Assessment",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

BASE_DIR = Path(__file__).resolve().parent
PIPELINE_PATH = BASE_DIR / "models" / "ckd_pipeline.pkl"
METRICS_PATH = BASE_DIR / "models" / "metrics.json"

HIGH_RISK_PRESET: dict[str, Any] = {
    "age": 62,
    "bp": 90,
    "sg": 1.010,
    "al": 3,
    "su": 2,
    "bgr": 210,
    "bu": 75,
    "sc": 3.6,
    "sod": 131,
    "pot": 5.1,
    "hemo": 9.4,
    "pcv": 29,
    "wc": 10800,
    "rc": 3.4,
    "rbc": "abnormal",
    "pc": "abnormal",
    "pcc": "present",
    "ba": "notpresent",
    "htn": "yes",
    "dm": "yes",
    "cad": "no",
    "appet": "poor",
    "pe": "yes",
    "ane": "yes",
}

NORMAL_PRESET: dict[str, Any] = {
    "age": 42,
    "bp": 70,
    "sg": 1.020,
    "al": 0,
    "su": 0,
    "bgr": 98,
    "bu": 28,
    "sc": 0.9,
    "sod": 141,
    "pot": 4.4,
    "hemo": 15.1,
    "pcv": 46,
    "wc": 7200,
    "rc": 5.2,
    "rbc": "normal",
    "pc": "normal",
    "pcc": "notpresent",
    "ba": "notpresent",
    "htn": "no",
    "dm": "no",
    "cad": "no",
    "appet": "good",
    "pe": "no",
    "ane": "no",
}

DEFAULT_PRESET: dict[str, Any] = {
    "age": 48,
    "bp": 80,
    "sg": 1.020,
    "al": 0,
    "su": 0,
    "bgr": 108,
    "bu": 33,
    "sc": 1.0,
    "sod": 140,
    "pot": 4.4,
    "hemo": 14.2,
    "pcv": 43,
    "wc": 7600,
    "rc": 4.9,
    "rbc": "normal",
    "pc": "normal",
    "pcc": "notpresent",
    "ba": "notpresent",
    "htn": "no",
    "dm": "no",
    "cad": "no",
    "appet": "good",
    "pe": "no",
    "ane": "no",
}

DISPLAY_UNITS = {
    "age": "yrs",
    "bp": "mm/Hg",
    "sg": "",
    "al": "/ 5",
    "su": "/ 5",
    "bgr": "mg/dL",
    "bu": "mg/dL",
    "sc": "mg/dL",
    "sod": "mEq/L",
    "pot": "mEq/L",
    "hemo": "g/dL",
    "pcv": "%",
    "wc": "/cumm",
    "rc": "M/cmm",
}

NUMERIC_WIDGET_BOUNDS: dict[str, tuple[float, float, bool]] = {
    "age": (1, 100, True),
    "bp": (40, 200, True),
    "bgr": (20, 500, True),
    "bu": (1, 400, True),
    "sc": (0.1, 80.0, False),
    "hemo": (3.0, 20.0, False),
    "pcv": (8, 60, True),
    "wc": (2000, 30000, True),
    "rc": (2.0, 8.5, False),
    "sod": (100, 170, True),
    "pot": (2.0, 10.0, False),
}

SG_OPTIONS = [1.005, 1.010, 1.015, 1.020, 1.025]

CATEGORICAL_VALUE_SYNONYMS: dict[str, dict[str, str]] = {
    "rbc": {"normal": "normal", "norm": "normal", "abnormal": "abnormal", "abn": "abnormal"},
    "pc": {"normal": "normal", "norm": "normal", "abnormal": "abnormal", "abn": "abnormal"},
    "pcc": {
        "present": "present",
        "yes": "present",
        "pos": "present",
        "positive": "present",
        "notpresent": "notpresent",
        "not present": "notpresent",
        "absent": "notpresent",
        "no": "notpresent",
        "neg": "notpresent",
        "negative": "notpresent",
    },
    "ba": {
        "present": "present",
        "yes": "present",
        "pos": "present",
        "positive": "present",
        "notpresent": "notpresent",
        "not present": "notpresent",
        "absent": "notpresent",
        "no": "notpresent",
        "neg": "notpresent",
        "negative": "notpresent",
    },
    "htn": {"yes": "yes", "y": "yes", "true": "yes", "present": "yes", "positive": "yes", "no": "no", "n": "no", "false": "no", "absent": "no", "negative": "no"},
    "dm": {"yes": "yes", "y": "yes", "true": "yes", "present": "yes", "positive": "yes", "no": "no", "n": "no", "false": "no", "absent": "no", "negative": "no"},
    "cad": {"yes": "yes", "y": "yes", "true": "yes", "present": "yes", "positive": "yes", "no": "no", "n": "no", "false": "no", "absent": "no", "negative": "no"},
    "appet": {"good": "good", "normal": "good", "poor": "poor", "low": "poor", "bad": "poor"},
    "pe": {"yes": "yes", "y": "yes", "true": "yes", "present": "yes", "positive": "yes", "no": "no", "n": "no", "false": "no", "absent": "no", "negative": "no"},
    "ane": {"yes": "yes", "y": "yes", "true": "yes", "present": "yes", "positive": "yes", "no": "no", "n": "no", "false": "no", "absent": "no", "negative": "no"},
}

# Ordered longest/most-specific aliases first to prevent partial text matches
FEATURE_ALIASES: list[tuple[str, tuple[str, ...]]] = [
    ("sc", ("serum creatinine", "creatinine", "s. creatinine", "s creatinine", "sc")),
    ("bu", ("blood urea nitrogen", "blood urea", "urea", "bun", "bu")),
    ("bgr", ("blood glucose random", "random blood glucose", "random glucose", "blood glucose", "glucose", "rbs", "bgr")),
    ("hemo", ("hemoglobin", "haemoglobin", "hemo", "hgb", "hb")),
    ("pcv", ("packed cell volume", "hematocrit", "haematocrit", "pcv", "hct")),
    ("wc", ("white blood cell count", "wbc count", "white blood cells", "wbc", "leukocytes", "wc")),
    ("rc", ("red blood cell count", "rbc count", "erythrocytes", "rc")),
    ("rbc", ("red blood cells", "urine rbc", "rbc")),
    ("pcc", ("pus cell clumps", "pus clumps", "pcc")),
    ("pc", ("pus cell", "pus cells", "pc")),
    ("ba", ("bacteria", "ba")),
    ("sg", ("specific gravity", "urine sg", "sg")),
    ("al", ("albumin", "urine albumin", "al")),
    ("su", ("sugar", "urine sugar", "su")),
    ("sod", ("serum sodium", "sodium", "sod", "na")),
    ("pot", ("serum potassium", "potassium", "pot", "k")),
    ("bp", ("blood pressure", "diastolic bp", "bp")),
    ("age", ("patient age", "age")),
    ("htn", ("hypertension", "high blood pressure", "htn")),
    ("dm", ("diabetes mellitus", "diabetes", "dm")),
    ("cad", ("coronary artery disease", "coronary disease", "cad")),
    ("appet", ("appetite", "appet")),
    ("pe", ("pedal edema", "edema", "oedema", "pe")),
    ("ane", ("anemia", "anaemia", "ane")),
]

ALIAS_TO_FEATURE: dict[str, str] = {
    alias: feat for feat, aliases in FEATURE_ALIASES for alias in aliases
}


def inject_custom_css() -> None:
    """Apply subtle clinical light-mode typography and badge styling."""
    st.markdown(
        """<style>
.block-container {
  padding-top: 1.6rem;
  padding-bottom: 2rem;
  max-width: 1220px;
}
.header-block {
  margin-bottom: 0.55rem;
}
.header-title {
  font-size: 1.75rem;
  font-weight: 700;
  color: #0F172A;
  line-height: 1.2;
  margin: 0;
  letter-spacing: -0.02em;
}
.header-subtitle {
  font-size: 0.95rem;
  color: #475569;
  margin: 0.2rem 0 0 0;
}
.section-kicker {
  font-size: 0.78rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  color: #0F766E;
  margin-bottom: 0.4rem;
}
.risk-banner {
  border-radius: 0.6rem;
  padding: 1rem 1.1rem;
  border: 1px solid;
  margin-bottom: 0.9rem;
}
.risk-banner-high {
  background-color: #FEF2F2;
  border-color: #FECACA;
  color: #991B1B;
}
.risk-banner-low {
  background-color: #ECFDF5;
  border-color: #A7F3D0;
  color: #065F46;
}
.risk-label {
  font-size: 0.75rem;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  opacity: 0.85;
  margin-bottom: 0.2rem;
}
.risk-value {
  font-size: 1.4rem;
  font-weight: 700;
  line-height: 1.25;
}
.factor-row {
  display: flex;
  justify-content: space-between;
  align-items: center;
  padding: 0.48rem 0.65rem;
  border-radius: 0.45rem;
  background-color: #F8FAFC;
  border: 1px solid #E2E8F0;
  margin-bottom: 0.4rem;
  font-size: 0.87rem;
}
.factor-name {
  font-weight: 600;
  color: #0F172A;
}
.factor-meta {
  color: #475569;
  font-size: 0.8rem;
}
.pill-risk {
  font-size: 0.74rem;
  font-weight: 600;
  padding: 0.16rem 0.5rem;
  border-radius: 999px;
  background-color: #FEE2E2;
  color: #991B1B;
  white-space: nowrap;
}
.pill-safe {
  font-size: 0.74rem;
  font-weight: 600;
  padding: 0.16rem 0.5rem;
  border-radius: 999px;
  background-color: #D1FAE5;
  color: #065F46;
  white-space: nowrap;
}
.disclaimer-box {
  margin-top: 1.5rem;
  padding: 0.85rem 1rem;
  border-radius: 0.6rem;
  background-color: #FFFFFF;
  border: 1px solid #E2E8F0;
  color: #475569;
  font-size: 0.83rem;
  line-height: 1.45;
}
</style>""",
        unsafe_allow_html=True,
    )


@st.cache_resource(show_spinner="Loading clinical ML pipeline...")
def load_artifacts() -> tuple[dict[str, Any], dict[str, Any]]:
    """Load the serialized scikit-learn pipeline and evaluation metrics."""
    if not PIPELINE_PATH.exists() or not METRICS_PATH.exists():
        import train_model

        train_model.main()
    artifact = joblib.load(PIPELINE_PATH)
    metrics = json.loads(METRICS_PATH.read_text(encoding="utf-8"))
    return artifact, metrics


@st.cache_data(show_spinner=False)
def prepare_insights_tables(
    metrics: dict[str, Any],
    feature_labels: dict[str, str],
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Build cached DataFrames for model comparison, feature importance, and cohort stats."""
    perf_df = pd.DataFrame(
        [
            {
                "Model": m["model"],
                "Accuracy": m["accuracy"],
                "Precision": m["precision"],
                "Recall": m["recall"],
                "F1-Score": m["f1_score"],
                "ROC-AUC": m["roc_auc"],
                "CV F1 Mean": m["cv_f1_mean"],
                "CV ROC-AUC": m["cv_roc_auc_mean"],
            }
            for m in metrics["models"]
        ]
    )

    imp_items = sorted(
        metrics["feature_importances"].items(),
        key=lambda x: x[1],
        reverse=True,
    )[:10]
    imp_df = pd.DataFrame(
        [{"Feature": feature_labels.get(k, k), "Importance": v} for k, v in imp_items]
    )

    summary = metrics["dataset_summary"]
    num_stats = summary["numeric_stats"]
    missing_counts = summary["missing_counts"]
    dataset_df = pd.DataFrame(
        [
            {
                "Biomarker": feature_labels.get(feat, feat),
                "CKD Median": stats["ckd_median"],
                "Not-CKD Median": stats["notckd_median"],
                "Cohort Min": stats["min"],
                "Cohort Max": stats["max"],
                "Missing Values": missing_counts.get(feat, 0),
            }
            for feat, stats in num_stats.items()
        ]
    )
    return perf_df, imp_df, dataset_df


def init_session_state() -> None:
    """Initialize widget and report upload state with baseline clinical values."""
    if "active_profile" not in st.session_state:
        st.session_state["active_profile"] = "Baseline Profile"
    if "uploaded_report_meta" not in st.session_state:
        st.session_state["uploaded_report_meta"] = None
    if "uploaded_extracted_df" not in st.session_state:
        st.session_state["uploaded_extracted_df"] = None
    if "last_uploaded_sig" not in st.session_state:
        st.session_state["last_uploaded_sig"] = None
    for key, val in DEFAULT_PRESET.items():
        widget_key = f"input_{key}"
        if widget_key not in st.session_state:
            st.session_state[widget_key] = val


def apply_preset(preset: dict[str, Any], label: str) -> None:
    """Populate all clinical input widgets from a chosen preset profile."""
    for key, val in preset.items():
        st.session_state[f"input_{key}"] = val
    st.session_state["active_profile"] = label
    st.session_state["uploaded_report_meta"] = None
    st.session_state["uploaded_extracted_df"] = None


def mark_custom_profile() -> None:
    """Switch active inference to live form inputs when a widget changes."""
    st.session_state["active_profile"] = "Custom Clinical Input"
    st.session_state["uploaded_extracted_df"] = None


def coerce_feature_value(feat: str, raw_val: Any) -> Any:
    """Normalize and validate an extracted raw biomarker value for the schema and widgets."""
    if raw_val is None or pd.isna(raw_val):
        return None

    text = str(raw_val).replace("\t", " ").strip()
    if text.lower() in {"", "?", "nan", "none", "null", "na", "n/a", "-"}:
        return None

    if feat in CATEGORICAL_VALUE_SYNONYMS:
        cleaned = re.sub(r"[^a-z\s]", " ", text.lower()).strip()
        cleaned = re.sub(r"\s+", " ", cleaned)
        synonyms = CATEGORICAL_VALUE_SYNONYMS[feat]
        if cleaned in synonyms:
            return synonyms[cleaned]
        for token in cleaned.split():
            if token in synonyms:
                return synonyms[token]
        return None

    num_match = re.search(r"[-+]?\d*\.?\d+", text.replace(",", ""))
    if not num_match:
        return None
    val = float(num_match.group(0))

    if feat == "sg":
        return min(SG_OPTIONS, key=lambda opt: abs(opt - val))
    if feat in {"al", "su"}:
        return int(min(5, max(0, round(val))))
    if feat in NUMERIC_WIDGET_BOUNDS:
        low, high, is_int = NUMERIC_WIDGET_BOUNDS[feat]
        clamped = min(high, max(low, val))
        return int(round(clamped)) if is_int else round(clamped, 2)
    return val


def normalize_col_name(col: str) -> str:
    """Normalize a column header for alias matching."""
    cleaned = re.sub(r"\([^)]*\)", " ", str(col).lower())
    cleaned = re.sub(r"[^a-z0-9.\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip()


def parse_csv_report(raw_bytes: bytes, all_features: list[str]) -> tuple[dict[str, Any], list[str]]:
    """Extract clinical biomarkers from the first row of an uploaded CSV file."""
    warnings: list[str] = []
    df = None
    for encoding in ("utf-8-sig", "utf-8", "latin-1"):
        try:
            df = pd.read_csv(io.BytesIO(raw_bytes), encoding=encoding)
            break
        except Exception:
            continue

    if df is None or df.empty:
        return {}, ["The uploaded CSV file is empty or could not be parsed."]

    if len(df) > 1:
        warnings.append(
            f"CSV contains {len(df)} rows; analyzed the first patient row."
        )

    row = df.iloc[0]
    extracted: dict[str, Any] = {}
    for col in df.columns:
        norm_col = normalize_col_name(col)
        feat = None
        if norm_col in all_features:
            feat = norm_col
        elif norm_col in ALIAS_TO_FEATURE:
            feat = ALIAS_TO_FEATURE[norm_col]
        else:
            for alias, target_feat in ALIAS_TO_FEATURE.items():
                if len(alias) >= 3 and re.search(rf"\b{re.escape(alias)}\b", norm_col):
                    feat = target_feat
                    break
        if feat and feat not in extracted:
            coerced = coerce_feature_value(feat, row[col])
            if coerced is not None:
                extracted[feat] = coerced

    if not extracted:
        warnings.append(
            "No matching CKD biomarker columns were found in the CSV header."
        )
    return extracted, warnings


def parse_text_report(text: str) -> tuple[dict[str, Any], list[str]]:
    """Extract clinical biomarkers from TXT or PDF text using key-value regex patterns."""
    extracted: dict[str, Any] = {}
    warnings: list[str] = []

    normalized_text = text.replace("\r", "\n")
    # Search line-by-line first, then full text fallback for inline delimited pairs
    lines = [line.strip() for line in normalized_text.splitlines() if line.strip()]

    for feat, aliases in FEATURE_ALIASES:
        if feat in extracted:
            continue
        alias_pattern = "|".join(re.escape(a) for a in aliases)
        line_regex = re.compile(
            rf"(?<![a-z0-9])(?:{alias_pattern})(?:\s*\([^)]*\))?\s*(?:[:=\-]|is)?\s*"
            rf"([+-]?\d+(?:\.\d+)?|not\s+present|notpresent|abnormal|normal|present|absent|good|poor|yes|no|positive|negative)"
            rf"(?![a-z0-9])",
            flags=re.IGNORECASE,
        )
        for line in lines:
            match = line_regex.search(line)
            if match:
                coerced = coerce_feature_value(feat, match.group(1))
                if coerced is not None:
                    extracted[feat] = coerced
                    break

    if not extracted:
        warnings.append(
            "Could not identify recognized biomarker key-value pairs in the report text."
        )
    return extracted, warnings


def parse_uploaded_report(
    uploaded_file: Any,
    all_features: list[str],
) -> tuple[dict[str, Any], list[str]]:
    """Parse an uploaded CSV, TXT, PDF, or image report and return extracted values + warnings."""
    filename = uploaded_file.name
    ext = Path(filename).suffix.lower()
    raw_bytes = uploaded_file.getvalue()

    if ext == ".csv":
        return parse_csv_report(raw_bytes, all_features)

    if ext == ".txt":
        text = None
        for encoding in ("utf-8-sig", "utf-8", "latin-1"):
            try:
                text = raw_bytes.decode(encoding)
                break
            except UnicodeDecodeError:
                continue
        if not text or not text.strip():
            return {}, ["The uploaded TXT file is empty or unreadable."]
        return parse_text_report(text)

    if ext == ".pdf":
        try:
            import pypdf
        except ImportError:
            return {}, [
                "PDF text extraction requires `pypdf` (not installed in this environment). "
                "Upload a CSV/TXT report or enter clinical values manually below."
            ]
        try:
            reader = pypdf.PdfReader(io.BytesIO(raw_bytes))
            extracted_pages = [page.extract_text() or "" for page in reader.pages]
            text = "\n".join(extracted_pages).strip()
        except Exception as exc:
            return {}, [f"Could not read the uploaded PDF ({exc})."]

        if not text:
            return {}, [
                "No selectable text was found in this PDF (it may be a scanned image). "
                "Please enter values manually or upload a text-based PDF, CSV, or TXT file."
            ]
        return parse_text_report(text)

    if ext in {".png", ".jpg", ".jpeg"}:
        try:
            import pytesseract
            from PIL import Image
        except ImportError:
            return {}, [
                "Image OCR is unavailable because `pytesseract` / Tesseract OCR is not installed in this environment. "
                "Please upload a CSV, TXT, or text-based PDF report, or enter values manually below."
            ]
        try:
            image = Image.open(io.BytesIO(raw_bytes))
            text = pytesseract.image_to_string(image).strip()
        except Exception as exc:
            return {}, [
                f"Image OCR could not run ({exc}). Please enter values manually or upload a CSV/TXT/PDF report."
            ]
        if not text:
            return {}, ["OCR completed but detected no readable text in the uploaded image."]
        return parse_text_report(text)

    return {}, [f"Unsupported file type `{ext}`."]


def apply_uploaded_report(
    uploaded_file: Any,
    all_features: list[str],
) -> None:
    """Parse a newly uploaded file, pre-fill matching inputs, and build an imputer-ready row."""
    extracted, warnings = parse_uploaded_report(uploaded_file, all_features)
    missing_fields = [feat for feat in all_features if feat not in extracted]

    if extracted:
        for feat, val in extracted.items():
            st.session_state[f"input_{feat}"] = val
        # Keep missing form fields at baseline defaults so widgets stay valid
        for feat in missing_fields:
            st.session_state[f"input_{feat}"] = DEFAULT_PRESET[feat]

        # Store NaN for missing fields so the trained ML pipeline imputes them cleanly
        imputed_row = {feat: extracted.get(feat, np.nan) for feat in all_features}
        st.session_state["uploaded_extracted_df"] = pd.DataFrame(
            [imputed_row], columns=all_features
        )
        st.session_state["active_profile"] = f"Uploaded Report ({uploaded_file.name})"
    else:
        st.session_state["uploaded_extracted_df"] = None

    st.session_state["uploaded_report_meta"] = {
        "filename": uploaded_file.name,
        "extracted": extracted,
        "missing_fields": missing_fields,
        "warnings": warnings,
    }


def collect_patient_dataframe(all_features: list[str]) -> pd.DataFrame:
    """Build a single-row DataFrame matching the training pipeline schema."""
    uploaded_df = st.session_state.get("uploaded_extracted_df")
    if uploaded_df is not None:
        return uploaded_df
    row = {feat: st.session_state[f"input_{feat}"] for feat in all_features}
    return pd.DataFrame([row], columns=all_features)


def format_feature_value(feat: str, val: Any) -> str:
    """Format a clinical value cleanly with units for display."""
    if val is None or pd.isna(val):
        return "Imputed (missing in report)"
    unit = DISPLAY_UNITS.get(feat, "")
    if isinstance(val, str):
        formatted = val.capitalize()
        if val == "notpresent":
            formatted = "Not present"
        return formatted
    if feat == "sg":
        return f"{float(val):.3f}"
    if isinstance(val, float) and not val.is_integer():
        text = f"{val:.1f}"
    else:
        text = f"{int(round(float(val)))}"
    return f"{text} {unit}".strip()


def compute_top_clinical_factors(
    artifact: dict[str, Any],
    patient_df: pd.DataFrame,
    top_n: int = 5,
) -> list[dict[str, Any]]:
    """Compute top per-patient clinical drivers for the current prediction."""
    pipeline = artifact["pipeline"]
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    feature_labels: dict[str, str] = artifact["feature_labels"]
    cat_features: list[str] = artifact["categorical_features"]
    all_features: list[str] = artifact["all_features"]
    dataset_summary: dict[str, Any] = artifact["dataset_summary"]
    global_importances: dict[str, float] = artifact["feature_importances"]

    row = patient_df.iloc[0]

    if hasattr(classifier, "coef_"):
        x_transformed = preprocessor.transform(patient_df)[0]
        coef = np.asarray(classifier.coef_, dtype=float).ravel()
        contributions = x_transformed * coef
        transformed_names = preprocessor.get_feature_names_out()

        per_feature = {feat: 0.0 for feat in all_features}
        for t_name, contrib in zip(transformed_names, contributions):
            if t_name.startswith("num__"):
                raw_feat = t_name[len("num__") :]
                if raw_feat in per_feature:
                    per_feature[raw_feat] += float(contrib)
            elif t_name.startswith("cat__"):
                rest = t_name[len("cat__") :]
                for c_feat in cat_features:
                    if rest.startswith(f"{c_feat}_"):
                        per_feature[c_feat] += float(contrib)
                        break

        ranked = sorted(
            per_feature.items(),
            key=lambda item: abs(item[1]),
            reverse=True,
        )[:top_n]
        return [
            {
                "feature": feat,
                "label": feature_labels.get(feat, feat),
                "value_str": format_feature_value(feat, row[feat]),
                "score": float(score),
                "increases_risk": score > 0,
            }
            for feat, score in ranked
        ]

    # Fallback for tree-based models: combine global importance with deviation from healthy baseline
    healthy_modes = dataset_summary.get("categorical_notckd_modes", {})
    num_stats = dataset_summary.get("numeric_stats", {})
    ranked_items: list[dict[str, Any]] = []
    for feat in all_features:
        imp = float(global_importances.get(feat, 0.0))
        val = row[feat]
        if pd.isna(val):
            ranked_items.append(
                {
                    "feature": feat,
                    "label": feature_labels.get(feat, feat),
                    "value_str": "Imputed (missing in report)",
                    "score": 0.0,
                    "increases_risk": False,
                }
            )
            continue
        if feat in num_stats:
            healthy_med = float(num_stats[feat]["notckd_median"])
            ckd_med = float(num_stats[feat]["ckd_median"])
            span = max(float(num_stats[feat]["max"]) - float(num_stats[feat]["min"]), 1e-6)
            diff_ckd = abs(float(val) - ckd_med)
            diff_healthy = abs(float(val) - healthy_med)
            increases = diff_ckd < diff_healthy
            weight = imp * (0.5 + abs(float(val) - healthy_med) / span)
        else:
            healthy_val = healthy_modes.get(feat)
            increases = str(val) != str(healthy_val)
            weight = imp * (1.4 if increases else 0.6)
        ranked_items.append(
            {
                "feature": feat,
                "label": feature_labels.get(feat, feat),
                "value_str": format_feature_value(feat, val),
                "score": weight if increases else -weight,
                "increases_risk": increases,
            }
        )

    ranked_items.sort(key=lambda item: abs(item["score"]), reverse=True)
    return ranked_items[:top_n]


def render_header() -> None:
    """Render clean text title and one-line subtitle."""
    st.markdown(
        '<div class="header-block">'
        '<h1 class="header-title">RenalScope CKD Risk Screener</h1>'
        '<p class="header-subtitle">'
        "Interpretable machine learning screening built on the Chronic Kidney Disease clinical dataset."
        "</p>"
        "</div>",
        unsafe_allow_html=True,
    )


def render_preset_bar() -> None:
    """Render one-click profile preset buttons."""
    col1, col2, col3, col_badge = st.columns([1.2, 1.2, 0.8, 1.8])
    with col1:
        st.button(
            "Sample High-Risk Profile",
            type="primary",
            width="stretch",
            on_click=apply_preset,
            args=(HIGH_RISK_PRESET, "Sample High-Risk Profile"),
        )
    with col2:
        st.button(
            "Sample Normal Profile",
            width="stretch",
            on_click=apply_preset,
            args=(NORMAL_PRESET, "Sample Normal Profile"),
        )
    with col3:
        st.button(
            "Reset",
            width="stretch",
            on_click=apply_preset,
            args=(DEFAULT_PRESET, "Baseline Profile"),
        )
    with col_badge:
        st.markdown(
            f"<div style='padding-top:0.55rem; text-align:right; color:#475569; font-size:0.86rem;'>"
            f"Active input: <strong style='color:#0F172A;'>{st.session_state['active_profile']}</strong>"
            f"</div>",
            unsafe_allow_html=True,
        )


def render_report_uploader(artifact: dict[str, Any]) -> None:
    """Render the clinical report uploader, parse biomarkers, and show extraction notes."""
    all_features: list[str] = artifact["all_features"]
    feature_labels: dict[str, str] = artifact["feature_labels"]

    with st.container(border=True):
        st.markdown(
            '<div class="section-kicker">Upload Report File</div>',
            unsafe_allow_html=True,
        )
        uploaded_file = st.file_uploader(
            "Upload lab report (CSV, TXT, PDF, or image)",
            type=["csv", "txt", "pdf", "png", "jpg", "jpeg"],
            help="Automatically extracts matching CKD biomarkers, pre-fills the clinical form, and imputes missing fields.",
            label_visibility="collapsed",
        )

        if uploaded_file is not None:
            file_sig = (uploaded_file.name, uploaded_file.size)
            if st.session_state.get("last_uploaded_sig") != file_sig:
                st.session_state["last_uploaded_sig"] = file_sig
                apply_uploaded_report(uploaded_file, all_features)
        elif st.session_state.get("last_uploaded_sig") is not None:
            st.session_state["last_uploaded_sig"] = None
            st.session_state["uploaded_report_meta"] = None
            st.session_state["uploaded_extracted_df"] = None

        meta = st.session_state.get("uploaded_report_meta")
        if meta:
            extracted: dict[str, Any] = meta["extracted"]
            missing_fields: list[str] = meta["missing_fields"]
            for warn in meta["warnings"]:
                st.warning(warn)

            if extracted:
                extracted_summary = ", ".join(
                    f"{feat}={format_feature_value(feat, val)}"
                    for feat, val in list(extracted.items())[:8]
                )
                if len(extracted) > 8:
                    extracted_summary += f" (+{len(extracted) - 8} more)"
                st.success(
                    f"Extracted **{len(extracted)}** of {len(all_features)} biomarkers from "
                    f"**{meta['filename']}**: {extracted_summary}"
                )
                if missing_fields:
                    missing_names = ", ".join(
                        feature_labels.get(f, f) for f in missing_fields
                    )
                    st.info(
                        f"**{len(missing_fields)} missing fields** were imputed by the pipeline for "
                        f"screening (baseline defaults shown below for manual verification): {missing_names}"
                    )


def render_clinical_inputs() -> None:
    """Render grouped clinical and laboratory input widgets."""
    with st.container(border=True):
        st.markdown('<div class="section-kicker">1. Demographics &amp; Comorbidities</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.number_input(
                "Age (years)",
                min_value=1,
                max_value=100,
                step=1,
                key="input_age",
                on_change=mark_custom_profile,
            )
        with c2:
            st.number_input(
                "Blood Pressure (mm/Hg)",
                min_value=40,
                max_value=200,
                step=5,
                key="input_bp",
                on_change=mark_custom_profile,
            )
        with c3:
            st.selectbox(
                "Hypertension (htn)",
                options=["no", "yes"],
                format_func=lambda v: "Yes" if v == "yes" else "No",
                key="input_htn",
                on_change=mark_custom_profile,
            )
        with c4:
            st.selectbox(
                "Diabetes Mellitus (dm)",
                options=["no", "yes"],
                format_func=lambda v: "Yes" if v == "yes" else "No",
                key="input_dm",
                on_change=mark_custom_profile,
            )

    with st.container(border=True):
        st.markdown('<div class="section-kicker">2. Urinalysis Markers</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.select_slider(
                "Specific Gravity (sg)",
                options=SG_OPTIONS,
                format_func=lambda v: f"{v:.3f}",
                key="input_sg",
                on_change=mark_custom_profile,
            )
        with c2:
            st.select_slider(
                "Albumin (al)",
                options=[0, 1, 2, 3, 4, 5],
                key="input_al",
                on_change=mark_custom_profile,
            )
        with c3:
            st.select_slider(
                "Sugar (su)",
                options=[0, 1, 2, 3, 4, 5],
                key="input_su",
                on_change=mark_custom_profile,
            )

    with st.container(border=True):
        st.markdown('<div class="section-kicker">3. Renal &amp; Metabolic Blood Chemistry</div>', unsafe_allow_html=True)
        c1, c2, c3 = st.columns(3)
        with c1:
            st.number_input(
                "Random Glucose (bgr, mg/dL)",
                min_value=20,
                max_value=500,
                step=5,
                key="input_bgr",
                on_change=mark_custom_profile,
            )
        with c2:
            st.number_input(
                "Blood Urea (bu, mg/dL)",
                min_value=1,
                max_value=400,
                step=1,
                key="input_bu",
                on_change=mark_custom_profile,
            )
        with c3:
            st.number_input(
                "Serum Creatinine (sc, mg/dL)",
                min_value=0.1,
                max_value=80.0,
                step=0.1,
                format="%.1f",
                key="input_sc",
                on_change=mark_custom_profile,
            )

    with st.container(border=True):
        st.markdown('<div class="section-kicker">4. Complete Blood Count (CBC)</div>', unsafe_allow_html=True)
        c1, c2, c3, c4 = st.columns(4)
        with c1:
            st.number_input(
                "Hemoglobin (hemo, g/dL)",
                min_value=3.0,
                max_value=20.0,
                step=0.1,
                format="%.1f",
                key="input_hemo",
                on_change=mark_custom_profile,
            )
        with c2:
            st.number_input(
                "Packed Cell Vol. (pcv, %)",
                min_value=8,
                max_value=60,
                step=1,
                key="input_pcv",
                on_change=mark_custom_profile,
            )
        with c3:
            st.number_input(
                "WBC Count (wc, /cumm)",
                min_value=2000,
                max_value=30000,
                step=200,
                key="input_wc",
                on_change=mark_custom_profile,
            )
        with c4:
            st.number_input(
                "RBC Count (rc, M/cmm)",
                min_value=2.0,
                max_value=8.5,
                step=0.1,
                format="%.1f",
                key="input_rc",
                on_change=mark_custom_profile,
            )

    with st.expander("Additional Electrolytes, Microscopy & Symptoms (Optional)"):
        e1, e2, e3, e4 = st.columns(4)
        with e1:
            st.number_input(
                "Sodium (sod, mEq/L)",
                min_value=100,
                max_value=170,
                step=1,
                key="input_sod",
                on_change=mark_custom_profile,
            )
            st.selectbox(
                "Urine RBC (rbc)",
                options=["normal", "abnormal"],
                format_func=str.capitalize,
                key="input_rbc",
                on_change=mark_custom_profile,
            )
            st.selectbox(
                "Appetite (appet)",
                options=["good", "poor"],
                format_func=str.capitalize,
                key="input_appet",
                on_change=mark_custom_profile,
            )
        with e2:
            st.number_input(
                "Potassium (pot, mEq/L)",
                min_value=2.0,
                max_value=10.0,
                step=0.1,
                format="%.1f",
                key="input_pot",
                on_change=mark_custom_profile,
            )
            st.selectbox(
                "Pus Cell (pc)",
                options=["normal", "abnormal"],
                format_func=str.capitalize,
                key="input_pc",
                on_change=mark_custom_profile,
            )
            st.selectbox(
                "Pedal Edema (pe)",
                options=["no", "yes"],
                format_func=lambda v: "Yes" if v == "yes" else "No",
                key="input_pe",
                on_change=mark_custom_profile,
            )
        with e3:
            st.selectbox(
                "Pus Cell Clumps (pcc)",
                options=["notpresent", "present"],
                format_func=lambda v: "Present" if v == "present" else "Not present",
                key="input_pcc",
                on_change=mark_custom_profile,
            )
            st.selectbox(
                "Bacteria (ba)",
                options=["notpresent", "present"],
                format_func=lambda v: "Present" if v == "present" else "Not present",
                key="input_ba",
                on_change=mark_custom_profile,
            )
        with e4:
            st.selectbox(
                "Coronary Artery Dis. (cad)",
                options=["no", "yes"],
                format_func=lambda v: "Yes" if v == "yes" else "No",
                key="input_cad",
                on_change=mark_custom_profile,
            )
            st.selectbox(
                "Anemia (ane)",
                options=["no", "yes"],
                format_func=lambda v: "Yes" if v == "yes" else "No",
                key="input_ane",
                on_change=mark_custom_profile,
            )


def render_prediction_card(artifact: dict[str, Any], patient_df: pd.DataFrame) -> None:
    """Run inference and render the clinical risk card and top influencing factors."""
    pipeline = artifact["pipeline"]
    model_name = artifact["best_model_name"]

    proba = pipeline.predict_proba(patient_df)[0]
    notckd_prob = float(proba[0])
    ckd_prob = float(proba[1])
    is_ckd = ckd_prob >= 0.5
    confidence = max(ckd_prob, notckd_prob)

    with st.container(border=True):
        st.markdown('<div class="section-kicker">Clinical Risk Output</div>', unsafe_allow_html=True)

        if is_ckd:
            st.markdown(
                '<div class="risk-banner risk-banner-high">'
                '<div class="risk-label">Classification</div>'
                '<div class="risk-value">CKD Risk Detected</div>'
                "</div>",
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                '<div class="risk-banner risk-banner-low">'
                '<div class="risk-label">Classification</div>'
                '<div class="risk-value">Low CKD Risk (Not CKD)</div>'
                "</div>",
                unsafe_allow_html=True,
            )

        m1, m2 = st.columns(2)
        with m1:
            st.metric("Model Confidence", f"{confidence * 100:.1f}%")
        with m2:
            st.metric("CKD Probability", f"{ckd_prob * 100:.1f}%")

        prob_df = pd.DataFrame(
            {
                "Outcome": ["CKD Positive", "Not CKD"],
                "Probability": [ckd_prob, notckd_prob],
                "Label": [f"{ckd_prob * 100:.1f}%", f"{notckd_prob * 100:.1f}%"],
            }
        )

        bar_chart = (
            alt.Chart(prob_df)
            .mark_bar(cornerRadiusEnd=6, size=24)
            .encode(
                x=alt.X(
                    "Probability:Q",
                    scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%", title=None, gridColor="#E2E8F0"),
                ),
                y=alt.Y("Outcome:N", sort=["CKD Positive", "Not CKD"], axis=alt.Axis(title=None)),
                color=alt.Color(
                    "Outcome:N",
                    scale=alt.Scale(
                        domain=["CKD Positive", "Not CKD"],
                        range=["#DC2626", "#0F766E"],
                    ),
                    legend=None,
                ),
                tooltip=[
                    alt.Tooltip("Outcome:N", title="Class"),
                    alt.Tooltip("Probability:Q", title="Probability", format=".1%"),
                ],
            )
            .properties(height=95)
        )
        st.altair_chart(bar_chart, width="stretch")

        st.markdown(
            '<div class="section-kicker" style="margin-top:0.6rem;">Top Influencing Clinical Factors</div>',
            unsafe_allow_html=True,
        )

        top_factors = compute_top_clinical_factors(artifact, patient_df, top_n=5)
        for item in top_factors:
            pill_cls = "pill-risk" if item["increases_risk"] else "pill-safe"
            pill_text = "Increases CKD Risk" if item["increases_risk"] else "Supports Not-CKD"
            st.markdown(
                f'<div class="factor-row">'
                f"<div>"
                f'<div class="factor-name">{item["label"]}</div>'
                f'<div class="factor-meta">Current value: {item["value_str"]}</div>'
                f"</div>"
                f'<span class="{pill_cls}">{pill_text}</span>'
                f"</div>",
                unsafe_allow_html=True,
            )

        missing_in_eval = int(patient_df.iloc[0].isna().sum())
        if missing_in_eval > 0:
            st.caption(
                f"Active inference pipeline: {model_name} "
                f"({24 - missing_in_eval} extracted, {missing_in_eval} imputed)"
            )
        else:
            st.caption(f"Active inference pipeline: {model_name} (24 clinical features)")


def render_insights_tab(artifact: dict[str, Any], metrics: dict[str, Any]) -> None:
    """Render model comparison benchmarks, charts, and dataset summary."""
    summary = metrics["dataset_summary"]
    split_info = metrics["split"]
    best_model = metrics["best_model"]
    perf_df, imp_df, dataset_df = prepare_insights_tables(
        metrics, artifact["feature_labels"]
    )

    with st.container(border=True):
        st.metric("Cohort Records", f"{summary['total_rows']}")

    st.markdown("#### Model Benchmark Comparison")
    st.caption(
        f"Evaluated using stratified {split_info['train_rows']}/{split_info['test_rows']} train/test split "
        f"and {split_info['cv_folds']}-fold stratified cross-validation."
    )

    st.dataframe(
        perf_df,
        width="stretch",
        hide_index=True,
        column_config={
            "Accuracy": st.column_config.NumberColumn(format="%.4f"),
            "Precision": st.column_config.NumberColumn(format="%.4f"),
            "Recall": st.column_config.NumberColumn(format="%.4f"),
            "F1-Score": st.column_config.NumberColumn(format="%.4f"),
            "ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
            "CV F1 Mean": st.column_config.NumberColumn(format="%.4f"),
            "CV ROC-AUC": st.column_config.NumberColumn(format="%.4f"),
        },
    )

    c_left, c_right = st.columns(2)

    with c_left:
        with st.container(border=True):
            st.markdown("##### Test F1-Score & ROC-AUC by Model")
            chart_df = perf_df.melt(
                id_vars=["Model"],
                value_vars=["F1-Score", "ROC-AUC", "CV F1 Mean"],
                var_name="Metric",
                value_name="Score",
            )
            model_chart = (
                alt.Chart(chart_df)
                .mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4)
                .encode(
                    x=alt.X("Model:N", axis=alt.Axis(labelAngle=0, title=None)),
                    y=alt.Y(
                        "Score:Q",
                        scale=alt.Scale(domain=[0.85, 1.0]),
                        axis=alt.Axis(format=".0%", title="Score"),
                    ),
                    xOffset="Metric:N",
                    color=alt.Color(
                        "Metric:N",
                        scale=alt.Scale(
                            domain=["F1-Score", "ROC-AUC", "CV F1 Mean"],
                            range=["#0F766E", "#0284C7", "#64748B"],
                        ),
                        legend=alt.Legend(orient="bottom", title=None),
                    ),
                    tooltip=[
                        alt.Tooltip("Model:N"),
                        alt.Tooltip("Metric:N"),
                        alt.Tooltip("Score:Q", format=".4f"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(model_chart, width="stretch")

    with c_right:
        with st.container(border=True):
            st.markdown(f"##### Top Global Feature Importances ({best_model})")
            imp_chart = (
                alt.Chart(imp_df)
                .mark_bar(cornerRadiusEnd=4, color="#0F766E")
                .encode(
                    x=alt.X("Importance:Q", axis=alt.Axis(format=".1%", title="Normalized Weight")),
                    y=alt.Y("Feature:N", sort="-x", axis=alt.Axis(title=None)),
                    tooltip=[
                        alt.Tooltip("Feature:N"),
                        alt.Tooltip("Importance:Q", format=".2%"),
                    ],
                )
                .properties(height=280)
            )
            st.altair_chart(imp_chart, width="stretch")

    st.markdown("#### Dataset Clinical Profile & Missingness Summary")
    st.dataframe(dataset_df, width="stretch", hide_index=True)


def main() -> None:
    """Entrypoint for the Streamlit application."""
    inject_custom_css()
    render_header()

    try:
        artifact, metrics = load_artifacts()
    except (FileNotFoundError, ValueError) as exc:
        st.error(str(exc))
        st.stop()

    init_session_state()

    tab_assess, tab_insights = st.tabs(
        ["CKD Risk Assessment", "Model Comparison & Dataset Insights"]
    )

    with tab_assess:
        render_preset_bar()
        render_report_uploader(artifact)
        col_inputs, col_result = st.columns([1.35, 1.0], gap="large")
        with col_inputs:
            render_clinical_inputs()
        with col_result:
            patient_df = collect_patient_dataframe(artifact["all_features"])
            render_prediction_card(artifact, patient_df)

    with tab_insights:
        render_insights_tab(artifact, metrics)

    st.markdown(
        '<div class="disclaimer-box">'
        "<strong>Educational &amp; Research Disclaimer:</strong> This application is intended strictly for "
        "educational demonstration and exploratory data science evaluation using a historical clinical dataset. "
        "It is not a medical device, does not provide a clinical diagnosis, and must not replace evaluation by a "
        "qualified healthcare professional."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
