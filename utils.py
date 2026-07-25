from __future__ import annotations

import json
import warnings
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

try:
    from sklearn.exceptions import InconsistentVersionWarning
except ImportError:  # pragma: no cover
    InconsistentVersionWarning = Warning

warnings.filterwarnings("ignore", category=InconsistentVersionWarning)

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"
ASSETS_DIR = BASE_DIR / "assets"

FEATURES_MODEL = [
    "log_kepadatan_penduduk",
    "rata_rata_lama_sekolah",
    "tingkat_pengangguran_terbuka",
    "log_pdrb_per_kapita",
    "persentase_keluhan_kesehatan",
    "rasio_puskesmas_100rb",
]

FEATURE_LABELS = {
    "log_kepadatan_penduduk": "Kepadatan penduduk",
    "rata_rata_lama_sekolah": "Rata-rata lama sekolah",
    "tingkat_pengangguran_terbuka": "Tingkat pengangguran terbuka",
    "log_pdrb_per_kapita": "PDRB per kapita",
    "persentase_keluhan_kesehatan": "Keluhan kesehatan",
    "rasio_puskesmas_100rb": "Rasio puskesmas",
    "kepadatan_penduduk": "Kepadatan penduduk",
    "pdrb_per_kapita_adhk_ribu_rupiah": "PDRB per kapita ADHK",
    "persentase_penduduk_miskin": "Penduduk miskin",
}

PALETTE = {
    "navy": "#14213D",
    "blue": "#2563EB",
    "cyan": "#06B6D4",
    "teal": "#0F766E",
    "green": "#16A34A",
    "amber": "#F59E0B",
    "red": "#DC2626",
    "slate": "#64748B",
    "light": "#F8FAFC",
    "white": "#FFFFFF",
}


def load_css() -> str:
    css_path = ASSETS_DIR / "style.css"
    return css_path.read_text(encoding="utf-8") if css_path.exists() else ""


def load_integrated_data() -> pd.DataFrame:
    path = DATA_DIR / "data_integrasi_jatim_2021_2025_hasil_merge.csv"
    df = pd.read_csv(path, dtype={"kode_wilayah": "string"})
    df["kode_wilayah"] = df["kode_wilayah"].str.replace(r"\.0$", "", regex=True).str.zfill(4)
    return df


def load_model_data() -> pd.DataFrame:
    path = DATA_DIR / "data_siap_model_jatim_2021_2025.csv"
    df = pd.read_csv(path, dtype={"kode_wilayah": "string"})
    df["kode_wilayah"] = df["kode_wilayah"].str.replace(r"\.0$", "", regex=True).str.zfill(4)
    return df


def load_cluster_data() -> pd.DataFrame:
    path = DATA_DIR / "data_clustering_jatim_2025.xlsx"
    df = pd.read_excel(path, dtype={"kode_wilayah": "string"})
    df["kode_wilayah"] = df["kode_wilayah"].str.replace(r"\.0$", "", regex=True).str.zfill(4)
    return df


def load_metadata() -> tuple[pd.DataFrame, pd.DataFrame]:
    metadata = pd.read_excel(DATA_DIR / "metadata_sumber_data.xlsx", sheet_name="metadata_sumber")
    dictionary = pd.read_excel(DATA_DIR / "kamus_variabel.xlsx", sheet_name="kamus_variabel")
    return metadata, dictionary


def load_results() -> dict[str, pd.DataFrame]:
    ensemble_path = RESULTS_DIR / "hasil_ensemble_learning.xlsx"
    supervised_path = RESULTS_DIR / "hasil_supervised_learning.xlsx"
    unsupervised_path = RESULTS_DIR / "hasil_unsupervised_learning.xlsx"
    return {
        "all_models": pd.read_excel(ensemble_path, sheet_name="Semua Model"),
        "feature_importance": pd.read_excel(ensemble_path, sheet_name="Rata-rata Importance"),
        "ensemble_test": pd.read_excel(ensemble_path, sheet_name="Testing Ensemble"),
        "supervised_test": pd.read_excel(supervised_path, sheet_name="Hasil Testing"),
        "cluster_compare": pd.read_excel(unsupervised_path, sheet_name="Perbandingan Metode"),
        "cluster_profile": pd.read_excel(unsupervised_path, sheet_name="Profil Hier Asli"),
    }


def load_candidate_model() -> Any:
    return joblib.load(MODEL_DIR / "kandidat_model_akhir.pkl")


def load_model_info() -> dict[str, Any]:
    return json.loads((MODEL_DIR / "informasi_kandidat_model.json").read_text(encoding="utf-8"))


def load_cluster_config() -> dict[str, Any]:
    return json.loads((MODEL_DIR / "konfigurasi_clustering.json").read_text(encoding="utf-8"))


def prepare_prediction_frame(
    kepadatan: float,
    rls: float,
    tpt: float,
    pdrb: float,
    keluhan: float,
    rasio_puskesmas: float,
) -> pd.DataFrame:
    values = {
        "log_kepadatan_penduduk": np.log1p(float(kepadatan)),
        "rata_rata_lama_sekolah": float(rls),
        "tingkat_pengangguran_terbuka": float(tpt),
        "log_pdrb_per_kapita": np.log1p(float(pdrb)),
        "persentase_keluhan_kesehatan": float(keluhan),
        "rasio_puskesmas_100rb": float(rasio_puskesmas),
    }
    return pd.DataFrame([values], columns=FEATURES_MODEL)


def get_feature_importance(model: Any) -> pd.DataFrame:
    estimator = model.named_steps.get("model", model) if hasattr(model, "named_steps") else model
    if not hasattr(estimator, "feature_importances_"):
        return pd.DataFrame(columns=["fitur", "importance", "label"])
    values = np.asarray(estimator.feature_importances_, dtype=float)
    result = pd.DataFrame({"fitur": FEATURES_MODEL, "importance": values})
    result["label"] = result["fitur"].map(FEATURE_LABELS)
    return result.sort_values("importance", ascending=False).reset_index(drop=True)


def prediction_probability(model: Any, frame: pd.DataFrame) -> tuple[int, float]:
    pred = int(model.predict(frame)[0])
    if hasattr(model, "predict_proba"):
        prob = float(model.predict_proba(frame)[0, 1])
    elif hasattr(model, "decision_function"):
        score = float(model.decision_function(frame)[0])
        prob = float(1.0 / (1.0 + np.exp(-score)))
    else:
        prob = float(pred)
    return pred, prob


def format_number(value: float | int, decimals: int = 0) -> str:
    if pd.isna(value):
        return "–"
    text = f"{float(value):,.{decimals}f}"
    return text.replace(",", "_").replace(".", ",").replace("_", ".")


def format_percent(value: float, decimals: int = 1) -> str:
    return f"{format_number(value, decimals)}%"


def percentile_profile(row: pd.Series, reference: pd.DataFrame) -> pd.DataFrame:
    mapping = {
        "kepadatan_penduduk": "Kepadatan",
        "rata_rata_lama_sekolah": "RLS",
        "tingkat_pengangguran_terbuka": "TPT",
        "pdrb_per_kapita_adhk_ribu_rupiah": "PDRB/kapita",
        "persentase_keluhan_kesehatan": "Keluhan kesehatan",
        "rasio_puskesmas_100rb": "Rasio puskesmas",
    }
    records: list[dict[str, float | str]] = []
    for col, label in mapping.items():
        percentile = float((reference[col] <= row[col]).mean() * 100)
        records.append({"indikator": label, "persentil": percentile})
    return pd.DataFrame(records)


def out_of_range_flags(raw_data: pd.DataFrame, values: dict[str, float]) -> list[str]:
    flags: list[str] = []
    for col, value in values.items():
        if col not in raw_data.columns:
            continue
        low = float(raw_data[col].min())
        high = float(raw_data[col].max())
        if value < low or value > high:
            flags.append(
                f"{FEATURE_LABELS.get(col, col)} berada di luar rentang data pelatihan "
                f"({format_number(low, 2)}–{format_number(high, 2)})."
            )
    return flags
