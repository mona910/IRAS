from __future__ import annotations

import base64
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from utils import (
    FEATURE_LABELS,
    PALETTE,
    format_number,
    format_percent,
    get_feature_importance,
    load_candidate_model,
    load_cluster_config,
    load_cluster_data,
    load_css,
    load_integrated_data,
    load_metadata,
    load_model_data,
    load_model_info,
    load_results,
    out_of_range_flags,
    percentile_profile,
    prediction_probability,
    prepare_prediction_frame,
)

BASE_DIR = Path(__file__).resolve().parent
LOGO_PATH = BASE_DIR / "assets" / "logo_iras.png"
LOGO_B64 = base64.b64encode(LOGO_PATH.read_bytes()).decode("utf-8")

st.set_page_config(
    page_title="IRAS Jawa Timur",
    page_icon="📍",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(f"<style>{load_css()}</style>", unsafe_allow_html=True)

PLOT_TEMPLATE = "plotly_white"
COLOR_HIGH = "#D64C4C"
COLOR_LOW = "#17A673"
COLOR_CLUSTER = {1: "#0B63C7", 2: "#10B8A6"}
CLUSTER_NAMES = {
    1: "Cluster 1 · Wilayah campuran / perdesaan",
    2: "Cluster 2 · Wilayah perkotaan / ekonomi lebih kuat",
}


@st.cache_data(show_spinner=False)
def get_data():
    return (
        load_integrated_data(),
        load_model_data(),
        load_cluster_data(),
        load_results(),
        *load_metadata(),
    )


@st.cache_resource(show_spinner=False)
def get_model():
    return load_candidate_model()


integrated, model_data, cluster_data, results, metadata, dictionary = get_data()
model_info = load_model_info()
cluster_config = load_cluster_config()
map_coords = pd.read_json(BASE_DIR / "data" / "jatim_wilayah_coordinates.json")

try:
    model = get_model()
    model_error = None
except Exception as exc:  # pragma: no cover
    model = None
    model_error = exc


def clean_plot(fig: go.Figure, height: int = 420) -> go.Figure:
    fig.update_layout(
        template=PLOT_TEMPLATE,
        height=height,
        margin=dict(l=20, r=20, t=60, b=20),
        font=dict(family="Inter, Arial, sans-serif", color="#0F172A"),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        legend_title_text="",
        hoverlabel=dict(bgcolor="#0F172A", font_color="white"),
    )
    fig.update_xaxes(gridcolor="#E2E8F0", zeroline=False)
    fig.update_yaxes(gridcolor="#E2E8F0", zeroline=False)
    return fig


def logo_card(container_class: str) -> None:
        st.markdown(
                f'''
                <div class="logo-card {container_class}">
                    <img src="data:image/png;base64,{LOGO_B64}" alt="IRAS Jawa Timur" />
                </div>
                ''',
                unsafe_allow_html=True,
        )


def hero(title: str, description: str, eyebrow: str | None = None, show_logo: bool = False) -> None:
    c1, c2 = st.columns([1.65, 1]) if show_logo else st.columns([1, 0.001])
    with c1:
        eyebrow_html = f'<div class="eyebrow">{eyebrow}</div>' if eyebrow else ""
        st.markdown(
            f"""
            <div class="hero-box">
              {eyebrow_html}
              <h1>{title}</h1>
              <p>{description}</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    if show_logo:
        with c2:
            logo_card("hero-logo-card")


def section(title: str, subtitle: str = "") -> None:
    st.markdown(
        f"""
        <div class="section-head">
                    <div class="section-title">{title}</div>
          <p>{subtitle}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def metric_cards(cards: list[tuple[str, str, str]]) -> None:
    html = '<div class="metric-grid">'
    for label, value, note in cards:
        html += (
            '<div class="metric-card">'
            f'<div class="metric-label">{label}</div>'
            f'<div class="metric-value">{value}</div>'
            f'<div class="metric-note">{note}</div>'
            "</div>"
        )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)


def insight(text: str, tone: str = "default") -> None:
    st.markdown(
        f'<div class="insight-box {tone}">{text}</div>',
        unsafe_allow_html=True,
    )


def sidebar() -> str:
    with st.sidebar:
        pages = [
            "Beranda",
            "Profil Wilayah",
            "Prediksi Risiko",
            "Cluster Wilayah",
            "Insight Kebijakan",
        ]
        if st.session_state.get("page") not in pages:
            st.session_state["page"] = pages[0]

        logo_card("sidebar-logo-card")
        st.markdown(
            """
            <div class="sidebar-copy">
              <h3>IRAS Jawa Timur</h3>
              <p>Intelligent Regional Analytics System untuk membaca kondisi sosial, ekonomi, dan kesehatan kabupaten/kota Jawa Timur.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Pilih halaman",
            pages,
            key="page",
            label_visibility="collapsed",
        )
        st.markdown(
            f"""
            <div class="sidebar-mini-card">
              <strong>Model akhir</strong><br>
              AdaBoost · F1 testing {format_number(model_info['test_f1'], 4)}<br><br>
              <strong>Data</strong><br>
              38 kabupaten/kota · 2021–2025
            </div>
            """,
            unsafe_allow_html=True,
        )
    return page


page = sidebar()


@st.cache_data(show_spinner=False)
def latest_year_data() -> pd.DataFrame:
    max_year = int(integrated["tahun"].max())
    return integrated[integrated["tahun"] == max_year].copy()


@st.cache_data(show_spinner=False)
def build_risk_table() -> pd.DataFrame:
    latest = cluster_data.copy()
    if model is None:
        latest["probabilitas_tinggi"] = np.nan
        latest["prediksi_model"] = np.nan
        return latest

    probs: list[float] = []
    preds: list[int] = []
    for _, row in latest.iterrows():
        frame = prepare_prediction_frame(
            row["kepadatan_penduduk"],
            row["rata_rata_lama_sekolah"],
            row["tingkat_pengangguran_terbuka"],
            row["pdrb_per_kapita_adhk_ribu_rupiah"],
            row["persentase_keluhan_kesehatan"],
            row["rasio_puskesmas_100rb"],
        )
        pred, prob = prediction_probability(model, frame)
        preds.append(pred)
        probs.append(prob)

    latest["prediksi_model"] = preds
    latest["probabilitas_tinggi"] = probs
    latest["prediksi_label"] = latest["prediksi_model"].map({0: "Rendah", 1: "Tinggi"})
    return latest


latest = latest_year_data()
risk_table = build_risk_table()


PROVINCE_AVG_2025 = {
    "kemiskinan": latest["persentase_penduduk_miskin"].mean(),
    "rls": latest["rata_rata_lama_sekolah"].mean(),
    "pdrb": latest["pdrb_per_kapita_adhk_ribu_rupiah"].mean(),
    "kepadatan": latest["kepadatan_penduduk"].mean(),
    "keluhan": latest["persentase_keluhan_kesehatan"].mean(),
    "rasio": latest["rasio_puskesmas_100rb"].mean(),
}


def profile_story(row: pd.Series, ref: pd.DataFrame) -> str:
    stories: list[str] = []
    if row["persentase_penduduk_miskin"] > ref["persentase_penduduk_miskin"].median():
        stories.append("persentase kemiskinan wilayah ini berada di atas median kabupaten/kota Jawa Timur")
    else:
        stories.append("persentase kemiskinan wilayah ini berada di bawah median kabupaten/kota Jawa Timur")

    if row["rata_rata_lama_sekolah"] < ref["rata_rata_lama_sekolah"].mean():
        stories.append("rata-rata lama sekolah masih di bawah rerata provinsi")
    else:
        stories.append("rata-rata lama sekolah sudah berada di atas rerata provinsi")

    if row["pdrb_per_kapita_adhk_ribu_rupiah"] < ref["pdrb_per_kapita_adhk_ribu_rupiah"].median():
        stories.append("kapasitas ekonomi wilayah relatif lebih rendah")
    else:
        stories.append("kapasitas ekonomi wilayah relatif lebih kuat")

    if row["rasio_puskesmas_100rb"] < ref["rasio_puskesmas_100rb"].mean():
        stories.append("akses fasilitas kesehatan dasar relatif lebih terbatas")
    else:
        stories.append("dukungan fasilitas kesehatan dasar relatif memadai")

    return "Wilayah ini menunjukkan bahwa " + "; ".join(stories) + "."


def recommendation_bullets(row: pd.Series, ref: pd.DataFrame) -> list[str]:
    recs: list[str] = []
    if row["rata_rata_lama_sekolah"] < ref["rata_rata_lama_sekolah"].quantile(0.4):
        recs.append("Perlu penguatan akses pendidikan menengah, pendidikan nonformal, dan program penuntasan sekolah.")
    if row["pdrb_per_kapita_adhk_ribu_rupiah"] < ref["pdrb_per_kapita_adhk_ribu_rupiah"].quantile(0.4):
        recs.append("Perlu intervensi ekonomi lokal melalui penguatan sektor produktif, UMKM, dan penciptaan lapangan kerja.")
    if row["rasio_puskesmas_100rb"] < ref["rasio_puskesmas_100rb"].quantile(0.4):
        recs.append("Perlu penguatan akses pelayanan kesehatan primer dan pemerataan fasilitas kesehatan dasar.")
    if row["persentase_keluhan_kesehatan"] > ref["persentase_keluhan_kesehatan"].quantile(0.6):
        recs.append("Perlu perhatian pada pencegahan penyakit, promosi kesehatan, dan peningkatan layanan kesehatan masyarakat.")
    if not recs:
        recs.append("Kondisi wilayah relatif baik; fokus dapat diarahkan pada menjaga konsistensi program dan pemantauan berkala.")
    return recs[:3]


def cluster_summary_table() -> pd.DataFrame:
    summary = (
        cluster_data.groupby("cluster_terpilih")
        .agg(
            jumlah_wilayah=("kabupaten_kota", "count"),
            kemiskinan_rata2=("persentase_penduduk_miskin", "mean"),
            rls_rata2=("rata_rata_lama_sekolah", "mean"),
            pdrb_rata2=("pdrb_per_kapita_adhk_ribu_rupiah", "mean"),
            rasio_puskesmas_rata2=("rasio_puskesmas_100rb", "mean"),
        )
        .reset_index()
    )
    summary["label"] = summary["cluster_terpilih"].map(CLUSTER_NAMES)
    return summary


if page == "Beranda":
    hero(
        "Dashboard Profil Kemiskinan Regional Jawa Timur",
        "IRAS membantu membaca kondisi wilayah melalui kombinasi indikator sosial, ekonomi, dan kesehatan. Fokus utama web ini adalah memahami profil daerah, memeriksa risiko relatif, melihat segmentasi wilayah, dan menarik insight kebijakan secara cepat.",
        eyebrow="Intelligent Regional Analytics System · 2021–2025",
    )

    high_count = int((latest["kategori_kemiskinan"] == "Tinggi").sum())
    low_count = int((latest["kategori_kemiskinan"] == "Rendah").sum())
    metric_cards(
        [
            ("Kabupaten/Kota", "38", "Cakupan seluruh wilayah Jawa Timur"),
            ("Rata-rata Kemiskinan 2025", format_percent(PROVINCE_AVG_2025["kemiskinan"], 2), "Rerata seluruh kabupaten/kota"),
            ("Wilayah Kategori Tinggi", str(high_count), f"Dibanding median tahunan · {low_count} wilayah kategori rendah"),
            ("Model Klasifikasi", "AdaBoost", f"F1 testing {format_number(model_info['test_f1'],4)}"),
        ]
    )

    c1, c2 = st.columns([1.3, 1])
    with c1:
        yearly = (
            integrated.groupby("tahun", as_index=False)
            .agg(
                rata_rata=("persentase_penduduk_miskin", "mean"),
                median=("persentase_penduduk_miskin", "median"),
            )
        )
        fig = go.Figure()
        fig.add_trace(
            go.Scatter(
                x=yearly["tahun"],
                y=yearly["rata_rata"],
                mode="lines+markers",
                name="Rata-rata",
                line=dict(color=PALETTE["blue"], width=4),
                marker=dict(size=8),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=yearly["tahun"],
                y=yearly["median"],
                mode="lines+markers",
                name="Median",
                line=dict(color=PALETTE["cyan"], width=3, dash="dot"),
                marker=dict(size=8),
            )
        )
        fig.update_layout(title="Tren kemiskinan kabupaten/kota 2021–2025")
        fig.update_xaxes(dtick=1, title="Tahun")
        fig.update_yaxes(title="Persentase penduduk miskin (%)")
        st.plotly_chart(clean_plot(fig, 430), use_container_width=True)
    with c2:
        top10 = latest.nlargest(10, "persentase_penduduk_miskin").sort_values("persentase_penduduk_miskin")
        fig = px.bar(
            top10,
            x="persentase_penduduk_miskin",
            y="kabupaten_kota",
            orientation="h",
            text_auto=".2f",
            color="persentase_penduduk_miskin",
            color_continuous_scale=["#FDE68A", "#F97316", "#C2410C"],
            title="10 wilayah dengan persentase kemiskinan tertinggi (2025)",
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(title="Persentase (%)")
        fig.update_yaxes(title="")
        st.plotly_chart(clean_plot(fig, 430), use_container_width=True)

    section("Ringkasan insight cepat", "Bagian ini membantu pengguna melihat kondisi umum tanpa harus membuka halaman teknis.")
    c1, c2 = st.columns(2)
    with c1:
        summary = cluster_summary_table()
        display_summary = summary[["label", "jumlah_wilayah", "kemiskinan_rata2", "rls_rata2"]].copy()
        display_summary.columns = ["Cluster", "Jumlah Wilayah", "Kemiskinan Rata-rata (%)", "RLS Rata-rata"]
        st.dataframe(display_summary.round(2), use_container_width=True, hide_index=True)
    with c2:
        importance = results["feature_importance"].copy()
        importance["label"] = importance["fitur"].map(FEATURE_LABELS).fillna(importance["fitur"])
        fig = px.bar(
            importance.sort_values("importance"),
            x="importance",
            y="label",
            orientation="h",
            color="importance",
            text=importance.sort_values("importance")["importance"].map(lambda x: f"{x:.1%}"),
            color_continuous_scale=["#B7E3F6", "#0B63C7", "#14213D"],
            title="Indikator yang paling informatif bagi model",
        )
        fig.update_layout(coloraxis_showscale=False)
        fig.update_xaxes(title="Kontribusi relatif")
        fig.update_yaxes(title="")
        st.plotly_chart(clean_plot(fig, 360), use_container_width=True)

    insight(
        "<strong>Apa maknanya?</strong> PDRB per kapita, rasio puskesmas, dan kepadatan penduduk merupakan tiga indikator yang paling membantu model membedakan wilayah kategori kemiskinan tinggi dan rendah. Dengan kata lain, kondisi kemiskinan regional tidak cukup dibaca dari satu indikator saja, tetapi perlu dipahami sebagai gabungan dinamika ekonomi, layanan dasar, dan struktur wilayah.",
        tone="accent",
    )

elif page == "Profil Wilayah":
    hero(
        "Profil wilayah secara ringkas dan mudah dibaca",
        "Pilih kabupaten/kota dan tahun untuk melihat posisi relatif wilayah, tren kemiskinan, serta interpretasi singkat yang langsung dapat digunakan dalam presentasi atau diskusi kebijakan.",
        eyebrow="Jelajahi kabupaten/kota",
    )

    wilayah_list = sorted(integrated["kabupaten_kota"].unique())
    c1, c2 = st.columns([2, 1])
    with c1:
        wilayah = st.selectbox("Kabupaten/Kota", wilayah_list, index=wilayah_list.index("Kota Surabaya") if "Kota Surabaya" in wilayah_list else 0)
    with c2:
        tahun = st.selectbox("Tahun", sorted(integrated["tahun"].unique(), reverse=True))

    row = integrated[(integrated["kabupaten_kota"] == wilayah) & (integrated["tahun"] == tahun)].iloc[0]
    ref = integrated[integrated["tahun"] == tahun]
    cluster_value = None
    if tahun == 2025 and wilayah in cluster_data["kabupaten_kota"].values:
        cluster_value = int(cluster_data.loc[cluster_data["kabupaten_kota"] == wilayah, "cluster_terpilih"].iloc[0])

    cluster_text = CLUSTER_NAMES.get(cluster_value, "Cluster tersedia untuk tahun 2025") if cluster_value else "Cluster hanya tersedia untuk profil tahun 2025"
    metric_cards(
        [
            ("Kemiskinan", format_percent(row["persentase_penduduk_miskin"], 2), f"Kategori {row['kategori_kemiskinan']}"),
            ("RLS", f"{format_number(row['rata_rata_lama_sekolah'], 2)} tahun", "Penduduk usia 25 tahun ke atas"),
            ("PDRB per Kapita", f"Rp {format_number(row['pdrb_per_kapita_adhk_ribu_rupiah'], 0)} ribu", "Atas dasar harga konstan"),
            ("Cluster Wilayah", str(cluster_value) if cluster_value else "—", cluster_text),
        ]
    )

    c1, c2 = st.columns([1.2, 1])
    with c1:
        trend = integrated[integrated["kabupaten_kota"] == wilayah].sort_values("tahun")
        provincial = integrated.groupby("tahun", as_index=False)["persentase_penduduk_miskin"].mean()
        fig = go.Figure()
        fig.add_trace(go.Scatter(x=trend["tahun"], y=trend["persentase_penduduk_miskin"], mode="lines+markers", name=wilayah, line=dict(color=PALETTE["blue"], width=4)))
        fig.add_trace(go.Scatter(x=provincial["tahun"], y=provincial["persentase_penduduk_miskin"], mode="lines+markers", name="Rata-rata Jatim", line=dict(color=PALETTE["slate"], width=3, dash="dash")))
        fig.update_layout(title=f"Tren persentase kemiskinan — {wilayah}")
        fig.update_xaxes(dtick=1, title="Tahun")
        fig.update_yaxes(title="Persentase (%)")
        st.plotly_chart(clean_plot(fig, 420), use_container_width=True)
    with c2:
        profile = percentile_profile(row, ref)
        fig = go.Figure(
            go.Scatterpolar(
                r=profile["persentil"],
                theta=profile["indikator"],
                fill="toself",
                line=dict(color=PALETTE["cyan"], width=3),
                fillcolor="rgba(16,184,166,.20)",
            )
        )
        fig.update_layout(title=f"Posisi relatif wilayah pada {tahun}", polar=dict(radialaxis=dict(visible=True, range=[0, 100])), showlegend=False)
        st.plotly_chart(clean_plot(fig, 420), use_container_width=True)

    section("Perbandingan dengan rata-rata Jawa Timur", "Nilai wilayah dapat dibandingkan langsung dengan rerata seluruh kabupaten/kota pada tahun yang sama.")
    compare_cols = [
        "kepadatan_penduduk",
        "rata_rata_lama_sekolah",
        "tingkat_pengangguran_terbuka",
        "pdrb_per_kapita_adhk_ribu_rupiah",
        "persentase_keluhan_kesehatan",
        "rasio_puskesmas_100rb",
    ]
    compare = pd.DataFrame(
        {
            "Indikator": [FEATURE_LABELS[c] for c in compare_cols],
            wilayah: [row[c] for c in compare_cols],
            "Rata-rata Jawa Timur": [ref[c].mean() for c in compare_cols],
        }
    )
    st.dataframe(compare.round(2), use_container_width=True, hide_index=True)

    insight(f"<strong>Interpretasi singkat.</strong> {profile_story(row, ref)}", tone="accent")

    recs = recommendation_bullets(row, ref)
    st.markdown("### Saran tindak lanjut")
    for item in recs:
        st.markdown(f"- {item}")

elif page == "Prediksi Risiko":
    hero(
        "Prediksi risiko kemiskinan relatif",
        "Masukkan indikator wilayah untuk memperoleh prediksi kategori tinggi atau rendah. Halaman ini dirancang sebagai alat simulasi cepat, bukan pengganti angka kemiskinan resmi BPS.",
        eyebrow="Simulasi AdaBoost",
    )

    if model_error is not None:
        st.error(
            "Model tidak dapat dimuat. Pastikan lingkungan menggunakan scikit-learn==1.6.1 sesuai requirements.txt. "
            f"Detail teknis: {model_error}"
        )
        st.stop()

    prefill_options = ["Input manual"] + sorted(cluster_data["kabupaten_kota"].unique().tolist())
    wilayah_prefill = st.selectbox("Gunakan data wilayah 2025 sebagai nilai awal", prefill_options)
    if wilayah_prefill == "Input manual":
        base = cluster_data.median(numeric_only=True)
        default_penduduk = int(cluster_data["jumlah_penduduk"].median())
        default_puskesmas = int(cluster_data["jumlah_puskesmas"].median())
    else:
        row_prefill = cluster_data[cluster_data["kabupaten_kota"] == wilayah_prefill].iloc[0]
        base = row_prefill
        default_penduduk = int(row_prefill["jumlah_penduduk"])
        default_puskesmas = int(row_prefill["jumlah_puskesmas"])

    with st.form("prediction_form"):
        c1, c2, c3 = st.columns(3)
        with c1:
            kepadatan = st.number_input("Kepadatan penduduk (jiwa/km²)", min_value=1.0, value=float(base["kepadatan_penduduk"]), step=10.0)
            rls = st.number_input("Rata-rata lama sekolah (tahun)", min_value=0.0, max_value=20.0, value=float(base["rata_rata_lama_sekolah"]), step=0.1)
        with c2:
            tpt = st.number_input("Tingkat pengangguran terbuka (%)", min_value=0.0, max_value=100.0, value=float(base["tingkat_pengangguran_terbuka"]), step=0.1)
            pdrb = st.number_input("PDRB per kapita ADHK (ribu rupiah)", min_value=1.0, value=float(base["pdrb_per_kapita_adhk_ribu_rupiah"]), step=500.0)
        with c3:
            keluhan = st.number_input("Keluhan kesehatan (%)", min_value=0.0, max_value=100.0, value=float(base["persentase_keluhan_kesehatan"]), step=0.1)
            jumlah_penduduk = st.number_input("Jumlah penduduk", min_value=1.0, value=float(default_penduduk), step=1000.0)
            jumlah_puskesmas = st.number_input("Jumlah puskesmas", min_value=1.0, value=float(default_puskesmas), step=1.0)
        submitted = st.form_submit_button("Jalankan prediksi", use_container_width=True)

    rasio = (jumlah_puskesmas / jumlah_penduduk) * 100000 if jumlah_penduduk > 0 else 0.0
    st.markdown(
        f"<div class='mini-banner'>Rasio puskesmas yang digunakan model dihitung otomatis sebesar <strong>{format_number(rasio, 2)}</strong> per 100.000 penduduk.</div>",
        unsafe_allow_html=True,
    )

    if submitted:
        frame = prepare_prediction_frame(kepadatan, rls, tpt, pdrb, keluhan, rasio)
        pred, probability = prediction_probability(model, frame)
        status_class = "status-high" if pred == 1 else "status-low"
        status_text = "Kemiskinan Tinggi" if pred == 1 else "Kemiskinan Rendah"
        st.markdown(
            f"""
            <div class="{status_class}">
              <h2>Prediksi: {status_text}</h2>
              <p>Probabilitas kelas tinggi: <strong>{probability:.1%}</strong></p>
            </div>
            """,
            unsafe_allow_html=True,
        )

        raw_values = {
            "kepadatan_penduduk": kepadatan,
            "rata_rata_lama_sekolah": rls,
            "tingkat_pengangguran_terbuka": tpt,
            "pdrb_per_kapita_adhk_ribu_rupiah": pdrb,
            "persentase_keluhan_kesehatan": keluhan,
            "rasio_puskesmas_100rb": rasio,
        }
        flags = out_of_range_flags(cluster_data, raw_values)
        if flags:
            st.warning("Sebagian input berada di luar cakupan data pembelajaran:\n\n- " + "\n- ".join(flags))

        c1, c2 = st.columns([1, 1])
        with c1:
            gauge = go.Figure(
                go.Indicator(
                    mode="gauge+number",
                    value=probability * 100,
                    number={"suffix": "%", "font": {"size": 36}},
                    title={"text": "Skor risiko relatif"},
                    gauge={
                        "axis": {"range": [0, 100]},
                        "bar": {"color": COLOR_HIGH if pred == 1 else COLOR_LOW},
                        "steps": [
                            {"range": [0, 50], "color": "#DCFCE7"},
                            {"range": [50, 100], "color": "#FEE2E2"},
                        ],
                        "threshold": {"line": {"color": "#0F172A", "width": 3}, "value": 50},
                    },
                )
            )
            st.plotly_chart(clean_plot(gauge, 360), use_container_width=True)
        with c2:
            importance = get_feature_importance(model)
            fig = px.bar(
                importance.sort_values("importance"),
                x="importance",
                y="label",
                orientation="h",
                color="importance",
                color_continuous_scale=["#B7E3F6", "#0B63C7", "#14213D"],
                title="Feature importance model AdaBoost",
                text=importance.sort_values("importance")["importance"].map(lambda x: f"{x:.1%}"),
            )
            fig.update_layout(coloraxis_showscale=False)
            fig.update_xaxes(title="Kontribusi relatif")
            fig.update_yaxes(title="")
            st.plotly_chart(clean_plot(fig, 360), use_container_width=True)

        st.markdown("### Interpretasi cepat")
        st.markdown(
            f"- Model memprediksi wilayah ini ke kategori **{status_text}**.")
        st.markdown(
            f"- Probabilitas kelas tinggi sebesar **{probability:.1%}** menunjukkan tingkat keyakinan model terhadap hasil prediksi.")
        if pdrb < latest["pdrb_per_kapita_adhk_ribu_rupiah"].median():
            st.markdown("- PDRB per kapita berada di bawah median wilayah tahun 2025 dan cenderung meningkatkan perhatian pada dimensi ekonomi.")
        if rls < latest["rata_rata_lama_sekolah"].median():
            st.markdown("- Rata-rata lama sekolah masih relatif rendah dibanding kondisi tengah kabupaten/kota Jawa Timur.")
        if rasio < latest["rasio_puskesmas_100rb"].median():
            st.markdown("- Rasio puskesmas di bawah median wilayah sehingga akses layanan dasar patut diperhatikan.")
        insight(
            "<strong>Catatan penting.</strong> Hasil ini bersifat klasifikasi relatif terhadap median tahunan dan dimaksudkan sebagai alat pendukung analisis. Hasil bukan angka kemiskinan resmi BPS dan tidak menggantikan evaluasi kebijakan berbasis lapangan.",
            tone="default",
        )

elif page == "Cluster Wilayah":
    hero(
        "Segmentasi wilayah Jawa Timur tahun 2025",
        "Cluster membantu melihat kelompok wilayah yang memiliki karakteristik serupa tanpa menggunakan variabel kemiskinan sebagai input utama. Halaman ini berguna untuk memahami tipologi daerah dan menyesuaikan pendekatan kebijakan.",
        eyebrow="Hierarchical Clustering",
    )

    compare = results["cluster_compare"].copy()
    metric_cards(
        [
            ("Metode terpilih", cluster_config["metode_terpilih"], "Metode utama segmentasi wilayah"),
            ("Jumlah cluster", str(cluster_config["jumlah_cluster_terpilih"]), "Konfigurasi akhir yang digunakan"),
            ("Silhouette score", format_number(float(compare.iloc[0]["silhouette_score"]), 4), "Semakin besar semakin baik"),
            ("Cakupan tahun", "2025", "38 kabupaten/kota"),
        ]
    )

    t1, t2 = st.tabs(["Visualisasi Cluster", "Profil dan Anggota"])
    with t1:
        c1, c2 = st.columns([1.2, 1])
        with c1:
            fig = px.scatter(
                cluster_data,
                x="PC1",
                y="PC2",
                color=cluster_data["cluster_terpilih"].astype(str),
                hover_name="kabupaten_kota",
                hover_data={"persentase_penduduk_miskin": ":.2f", "kategori_kemiskinan": True},
                color_discrete_map={"1": COLOR_CLUSTER[1], "2": COLOR_CLUSTER[2]},
                title="Pemetaan wilayah pada ruang PCA",
                labels={"color": "Cluster"},
            )
            fig.update_traces(marker=dict(size=12, line=dict(width=1, color="white")))
            st.plotly_chart(clean_plot(fig, 470), use_container_width=True)
        with c2:
            cross = pd.crosstab(cluster_data["cluster_terpilih"], cluster_data["kategori_kemiskinan"]).reset_index()
            cross_long = cross.melt(id_vars="cluster_terpilih", var_name="Kategori", value_name="Jumlah")
            fig = px.bar(
                cross_long,
                x="cluster_terpilih",
                y="Jumlah",
                color="Kategori",
                barmode="stack",
                color_discrete_map={"Tinggi": COLOR_HIGH, "Rendah": COLOR_LOW},
                title="Komposisi kategori kemiskinan per cluster",
            )
            fig.update_xaxes(title="Cluster", dtick=1)
            st.plotly_chart(clean_plot(fig, 470), use_container_width=True)

        insight(
            "<strong>Interpretasi singkat.</strong> Cluster 1 berisi wilayah yang lebih beragam dan banyak memuat kabupaten dengan kemiskinan relatif lebih tinggi. Cluster 2 berisi wilayah yang cenderung lebih urban atau mempunyai kapasitas ekonomi lebih kuat, dan seluruh anggotanya berada pada kategori kemiskinan rendah pada tahun 2025.",
            tone="accent",
        )

    with t2:
        selected_cluster = st.radio("Pilih cluster", [1, 2], horizontal=True)
        members = cluster_data[cluster_data["cluster_terpilih"] == selected_cluster].copy()
        means = members[
            [
                "persentase_penduduk_miskin",
                "kepadatan_penduduk",
                "rata_rata_lama_sekolah",
                "pdrb_per_kapita_adhk_ribu_rupiah",
                "rasio_puskesmas_100rb",
            ]
        ].mean()

        st.markdown(f"### {CLUSTER_NAMES[selected_cluster]}")
        metric_cards(
            [
                ("Jumlah anggota", str(len(members)), "Kabupaten/kota"),
                ("Kemiskinan rata-rata", format_percent(means['persentase_penduduk_miskin'], 2), "Profil tahun 2025"),
                ("RLS rata-rata", f"{format_number(means['rata_rata_lama_sekolah'], 2)} tahun", "Pendidikan"),
                ("PDRB per kapita", f"Rp {format_number(means['pdrb_per_kapita_adhk_ribu_rupiah'], 0)} ribu", "Ekonomi"),
            ]
        )
        member_table = members[
            [
                "kabupaten_kota",
                "persentase_penduduk_miskin",
                "kategori_kemiskinan",
                "rata_rata_lama_sekolah",
                "pdrb_per_kapita_adhk_ribu_rupiah",
                "rasio_puskesmas_100rb",
            ]
        ].sort_values("persentase_penduduk_miskin", ascending=False)
        st.dataframe(member_table.round(2), use_container_width=True, hide_index=True)

elif page == "Insight Kebijakan":
    hero(
        "Insight kebijakan dan wilayah prioritas",
        "Halaman ini menerjemahkan hasil model dan clustering menjadi ringkasan yang lebih siap pakai untuk diskusi kebijakan. Fokus utamanya adalah wilayah yang perlu perhatian lebih cepat dan jenis intervensi yang paling relevan.",
        eyebrow="Dari data menuju rekomendasi",
    )

    priority = risk_table.sort_values(["probabilitas_tinggi", "persentase_penduduk_miskin"], ascending=[False, False]).copy()
    top_priority = priority.head(10)

    metric_cards(
        [
            ("Prioritas tinggi model", str(int((risk_table["prediksi_label"] == "Tinggi").sum())), "Prediksi kategori tinggi tahun 2025"),
            ("Kemiskinan tertinggi", top_priority.iloc[0]["kabupaten_kota"], format_percent(top_priority.iloc[0]["persentase_penduduk_miskin"], 2)),
            ("RLS terendah", latest.sort_values("rata_rata_lama_sekolah").iloc[0]["kabupaten_kota"], f"{format_number(latest['rata_rata_lama_sekolah'].min(),2)} tahun"),
            ("PDRB per kapita terendah", latest.sort_values("pdrb_per_kapita_adhk_ribu_rupiah").iloc[0]["kabupaten_kota"], f"Rp {format_number(latest['pdrb_per_kapita_adhk_ribu_rupiah'].min(),0)} ribu"),
        ]
    )

    priority_geo = priority.merge(map_coords, on="kabupaten_kota", how="inner")
    map_fig = px.scatter_mapbox(
        priority_geo,
        lat="lat",
        lon="lon",
        color="prediksi_label",
        size="probabilitas_tinggi",
        size_max=20,
        zoom=6.5,
        center={"lat": -7.8, "lon": 112.3},
        hover_name="kabupaten_kota",
        hover_data={
            "lat": False,
            "lon": False,
            "persentase_penduduk_miskin": ":.2f",
            "probabilitas_tinggi": ":.1%",
            "kategori_kemiskinan": True,
            "cluster_terpilih": True,
        },
        color_discrete_map={"Tinggi": COLOR_HIGH, "Rendah": COLOR_LOW},
        title="Peta sebaran prioritas wilayah 2025",
    )
    map_fig.update_layout(mapbox_style="open-street-map")
    st.plotly_chart(clean_plot(map_fig, 560), use_container_width=True)

    c1, c2 = st.columns([1.2, 1])
    with c1:
        display_priority = top_priority[
            [
                "kabupaten_kota",
                "persentase_penduduk_miskin",
                "kategori_kemiskinan",
                "prediksi_label",
                "probabilitas_tinggi",
                "cluster_terpilih",
            ]
        ].copy()
        display_priority.columns = ["Kabupaten/Kota", "Kemiskinan (%)", "Kategori Aktual", "Prediksi Model", "Probabilitas Tinggi", "Cluster"]
        st.dataframe(display_priority.round(3), use_container_width=True, hide_index=True)
    with c2:
        issue_options = {
            "Pendidikan (RLS rendah)": ("rata_rata_lama_sekolah", True),
            "Ekonomi (PDRB per kapita rendah)": ("pdrb_per_kapita_adhk_ribu_rupiah", True),
            "Kesehatan (keluhan kesehatan tinggi)": ("persentase_keluhan_kesehatan", False),
            "Akses puskesmas rendah": ("rasio_puskesmas_100rb", True),
        }
        issue = st.selectbox("Lihat wilayah prioritas menurut dimensi", list(issue_options.keys()))
        col, ascending = issue_options[issue]
        ranking = latest.sort_values(col, ascending=ascending).head(10) if col != "persentase_keluhan_kesehatan" else latest.sort_values(col, ascending=False).head(10)
        fig = px.bar(
            ranking.sort_values(col),
            x=col,
            y="kabupaten_kota",
            orientation="h",
            text_auto=".2f",
            color=col,
            color_continuous_scale=["#E2E8F0", "#60A5FA", "#0B63C7"],
            title=f"Prioritas berdasarkan {issue}",
        )
        fig.update_layout(coloraxis_showscale=False)
        st.plotly_chart(clean_plot(fig, 420), use_container_width=True)

    section("Rekomendasi kebijakan tematik", "Rekomendasi di bawah ini dapat dipakai sebagai bahan awal diskusi dan penyesuaian program daerah.")
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(
            """
                        <div class="policy-card policy-education">
                            <div class="policy-kicker">Pendidikan</div>
              <h3>Pendidikan</h3>
              <ul>
                <li>Perkuat keberlanjutan sekolah dan pendidikan nonformal.</li>
                <li>Fokus pada wilayah dengan RLS rendah agar peningkatan kualitas SDM lebih merata.</li>
                <li>Sinergikan program pendidikan dengan pelatihan keterampilan lokal.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            """
                        <div class="policy-card policy-economy">
                            <div class="policy-kicker">Ekonomi</div>
              <h3>Ekonomi</h3>
              <ul>
                <li>Dorong sektor produktif lokal, UMKM, dan penciptaan lapangan kerja.</li>
                <li>Prioritaskan wilayah dengan PDRB per kapita rendah dan kemiskinan relatif tinggi.</li>
                <li>Gunakan pendekatan berbasis potensi wilayah, bukan intervensi seragam.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c3:
        st.markdown(
            """
                        <div class="policy-card policy-health">
                            <div class="policy-kicker">Kesehatan</div>
              <h3>Kesehatan</h3>
              <ul>
                <li>Tingkatkan layanan kesehatan primer di wilayah dengan rasio puskesmas rendah.</li>
                <li>Perkuat promosi kesehatan di wilayah dengan keluhan kesehatan relatif tinggi.</li>
                <li>Integrasikan intervensi kesehatan dengan program perlindungan sosial.</li>
              </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    insight(
        "<strong>Cara membaca halaman ini.</strong> Daftar prioritas bukan keputusan final, melainkan alat bantu untuk memusatkan perhatian pada wilayah yang secara relatif lebih membutuhkan intervensi. Penentuan kebijakan tetap perlu dipadukan dengan kajian lapangan dan kebijakan sektoral pemerintah daerah.",
        tone="accent",
    )

st.markdown(
    f"""
    <div class="footer-note">
      <strong>IRAS Jawa Timur</strong> · Syifa Nabila Motumona · Statistika Universitas Islam Indonesia<br>
      Python {sys.version_info.major}.{sys.version_info.minor} · Dashboard ini merupakan alat bantu analisis dan tidak menggantikan publikasi resmi BPS.
    </div>
    """,
    unsafe_allow_html=True,
)
