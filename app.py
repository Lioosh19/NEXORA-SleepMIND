"""SleepMind Streamlit Dashboard (Presentation-Ready: Mode Awam & Mode Dosen)."""

from __future__ import annotations

import json
from typing import Any

import altair as alt
import pandas as pd
import streamlit as st

from config.settings import get_settings
from src.data.loader import load_dataset
from src.data.validator import audit_dataset
from src.graph.workflow import get_workflow_mermaid, run_sleepmind_workflow
from src.models.predict import load_training_summary
from src.models.train import train_all_models

st.set_page_config(
    page_title="SleepMind — Analisis Pola Tidur & Performa Kognitif",
    page_icon="🌙",
    layout="wide",
)

# Solid, calm palette: Green/Teal (#15803D / #0F766E) for positive,
# Red (#DC2626) for negative/warning, Ocean Blue (#0369A1) for neutral accent.
# No purple, no indigo, no neon, no gradients.
ACCENT_TEAL = "#0F766E"
ACCENT_BLUE = "#0369A1"

CUSTOM_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Poppins:wght@400;500;600;700&display=swap');

html, body, [class*="css"], .stMarkdown, .stText, p, li, label, input, select, textarea, button {
    font-family: 'Poppins', sans-serif !important;
}

html, body, .stMarkdown p, .stMarkdown li {
    font-size: 18px !important;
    line-height: 1.65 !important;
    color: #0F172A;
}

h1 {
    font-family: 'Poppins', sans-serif !important;
    font-size: 2.3rem !important;
    font-weight: 700 !important;
    color: #0F172A !important;
}

h2 {
    font-family: 'Poppins', sans-serif !important;
    font-size: 1.75rem !important;
    font-weight: 600 !important;
    color: #0F766E !important;
}

h3 {
    font-family: 'Poppins', sans-serif !important;
    font-size: 1.35rem !important;
    font-weight: 600 !important;
    color: #1E293B !important;
}

.stButton > button {
    font-size: 18px !important;
    font-weight: 600 !important;
    padding: 0.6rem 1.4rem !important;
    border-radius: 8px !important;
    background-color: #0F766E !important;
    color: #FFFFFF !important;
    border: none !important;
}

.stButton > button:hover {
    background-color: #115E59 !important;
}

.sm-card {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 6px solid #15803D;
    border-radius: 8px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 1rem;
}

.sm-card-neg {
    background-color: #FEF2F2;
    border: 1px solid #FECACA;
    border-left: 6px solid #DC2626;
    border-radius: 8px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 1rem;
}

.sm-card-neutral {
    background-color: #FFFFFF;
    border: 1px solid #CBD5E1;
    border-left: 6px solid #0369A1;
    border-radius: 8px;
    padding: 1.1rem 1.3rem;
    margin-bottom: 1rem;
}

.sm-card-title {
    font-size: 1.15rem;
    font-weight: 600;
    color: #0F172A;
    margin-bottom: 0.45rem;
}

.sm-badge-pos {
    display: inline-block;
    background-color: #DCFCE7;
    color: #166534;
    font-weight: 600;
    font-size: 0.92rem;
    padding: 0.2rem 0.7rem;
    border-radius: 6px;
    margin-bottom: 0.5rem;
}

.sm-badge-neg {
    display: inline-block;
    background-color: #FEE2E2;
    color: #991B1B;
    font-weight: 600;
    font-size: 0.92rem;
    padding: 0.2rem 0.7rem;
    border-radius: 6px;
    margin-bottom: 0.5rem;
}

.sm-badge-neutral {
    display: inline-block;
    background-color: #E0F2FE;
    color: #075985;
    font-weight: 600;
    font-size: 0.92rem;
    padding: 0.2rem 0.7rem;
    border-radius: 6px;
    margin-bottom: 0.5rem;
}

.sm-line-pos {
    color: #166534;
    font-weight: 500;
    margin: 0.35rem 0;
}

.sm-line-neg {
    color: #991B1B;
    font-weight: 500;
    margin: 0.35rem 0;
}

.sm-line-neutral {
    color: #0F172A;
    margin: 0.35rem 0;
}
</style>
"""

SLEEP_QUALITY_OPTIONS = {
    "Sangat nyenyak dan bangun terasa segar": 2,
    "Cukup baik, hanya sesekali terbangun": 5,
    "Kurang nyenyak / sering terbangun di malam hari": 10,
    "Sangat terganggu / sulit tidur hampir setiap malam": 16,
}

SLEEPINESS_OPTIONS = {
    "Hampir tidak pernah mengantuk di siang hari": 4,
    "Kadang-kadang mengantuk ringan": 9,
    "Sering mengantuk saat beraktivitas": 15,
    "Sangat sering mengantuk / sulit menahan kantuk": 20,
}

ACTIVITY_OPTIONS = {
    "Jarang bergerak / hampir tidak pernah olahraga": 1,
    "Aktivitas ringan (jalan santai atau olahraga 1-2x seminggu)": 4,
    "Cukup aktif (olahraga rutin 3-4x seminggu)": 7,
    "Sangat aktif (olahraga hampir setiap hari)": 9,
}

STRESS_OPTIONS = {
    "Tenang / tingkat stres rendah": 8,
    "Stres sedang (masih terasa terkendali)": 19,
    "Stres tinggi / beban pikiran terasa berat": 32,
}

EMOTION_OPTIONS = {
    "Sulit mengendalikan emosi saat tertekan": 18,
    "Cukup mampu mengendalikan emosi": 38,
    "Sangat tenang dan mudah mengelola emosi": 56,
}

NODE_FRIENDLY_LABELS = {
    "validate_input": "Pemeriksaan Kelengkapan Data Masukan",
    "sleep_agent": "Agent 1 — Analisis Pola Tidur",
    "lifestyle_agent": "Agent 2 — Analisis Gaya Hidup & Stres",
    "cognitive_dispatch": "Sinkronisasi Hasil Awal",
    "attention_agent": "Agent 3 — Penilaian Perhatian & Kewaspadaan",
    "memory_agent": "Agent 4 — Penilaian Memori Kerja",
    "integration_agent": "Agent 5 — Integrasi Profil Kognitif",
    "feedback_loop": "Pemeriksaan Ulang Terkontrol",
    "recommendation_agent": "Agent 6 — Penyusunan Rekomendasi Edukatif",
}


def _render_status_card(
    title: str,
    items: list[tuple[str, str]],
    overall_tone: str = "pos",
    badge: str | None = None,
) -> None:
    """Render a card with per-line sentiment styling ('pos', 'neg', or 'neutral')."""
    card_cls = {
        "pos": "sm-card",
        "neg": "sm-card-neg",
        "neutral": "sm-card-neutral",
    }.get(overall_tone, "sm-card-neutral")
    badge_cls = {
        "pos": "sm-badge-pos",
        "neg": "sm-badge-neg",
        "neutral": "sm-badge-neutral",
    }.get(overall_tone, "sm-badge-neutral")

    badge_html = f'<div class="{badge_cls}">{badge}</div>' if badge else ""
    body_parts = []
    for text, tone in items:
        line_cls = {
            "pos": "sm-line-pos",
            "neg": "sm-line-neg",
            "neutral": "sm-line-neutral",
        }.get(tone, "sm-line-neutral")
        prefix = "✓ " if tone == "pos" else ("! " if tone == "neg" else "• ")
        body_parts.append(f'<p class="{line_cls}">{prefix}{text}</p>')

    st.markdown(
        f"""
        <div class="{card_cls}">
            <div class="sm-card-title">{title}</div>
            {badge_html}
            {"".join(body_parts)}
        </div>
        """,
        unsafe_allow_html=True,
    )


@st.cache_data
def _load_data_and_audit() -> tuple[pd.DataFrame, str, dict[str, Any]]:
    df, path = load_dataset()
    report = audit_dataset(df, path)
    return df, str(path), {
        "file_name": report.file_name,
        "n_rows": report.n_rows,
        "n_cols": report.n_cols,
        "duplicate_rows": report.duplicate_rows,
        "missing_total": sum(report.missing_values.values()),
        "missing_documented": report.missing_documented_columns,
        "warnings": report.warnings,
    }


def _ensure_models_trained(df: pd.DataFrame) -> dict[str, Any]:
    summary = load_training_summary()
    if not summary:
        summary = train_all_models(df=df)
        load_training_summary.cache_clear()
    return summary


def _render_overview(
    df: pd.DataFrame,
    dataset_path: str,
    audit_info: dict[str, Any],
    is_lecturer_mode: bool,
) -> None:
    st.title("SleepMind — Analisis Pola Tidur & Performa Kognitif")
    st.markdown(
        "Sistem **Multi-Agent AI** yang membaca pola tidur, kebiasaan harian, dan kondisi stres "
        "untuk membantu memahami profil **perhatian**, **memori kerja**, dan **kewaspadaan** seseorang."
    )

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Jumlah Partisipan", f"{audit_info['n_rows']} orang")
    c2.metric("Jumlah Aspek Diukur", f"{audit_info['n_cols']} variabel")
    c3.metric("Data Kosong", audit_info["missing_total"])
    c4.metric("Data Ganda", audit_info["duplicate_rows"])

    if is_lecturer_mode:
        st.info(
            f"Status Audit Dataset: `{audit_info['file_name']}` (`{dataset_path}`) | "
            f"Variabel terdokumentasi hilang: {audit_info['missing_documented'] or 'Tidak ada'}."
        )
    else:
        _render_status_card(
            "Apa yang Bisa Dilakukan di Aplikasi Ini?",
            [
                ("Mengisi data pola tidur & gaya hidup Anda di halaman Penilaian & Prediksi Individu.", "neutral"),
                ("Melihat cara kerja 6 agent secara umum di halaman Cara Kerja Sistem.", "neutral"),
                ("Membaca saran kebiasaan tidur yang disesuaikan dengan kondisi Anda di Rekomendasi Akhir.", "pos"),
            ],
            overall_tone="pos",
            badge="Siap Digunakan",
        )

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("Gambaran Pola Tidur Sampel")
        sleep_stats = (
            df[["Sleep_Hours", "Sleep_Quality_Score", "Daytime_Sleepiness"]]
            .describe()
            .T[["mean", "50%", "min", "max"]]
            .rename(
                index={
                    "Sleep_Hours": "Lama Tidur (jam)",
                    "Sleep_Quality_Score": "Skor Kualitas Tidur (0-20)",
                    "Daytime_Sleepiness": "Tingkat Kantuk Siang (0-24)",
                },
                columns={"mean": "Rata-rata", "50%": "Median", "min": "Minimum", "max": "Maksimum"},
            )
        )
        st.dataframe(sleep_stats.round(2), use_container_width=True)

    with col_b:
        st.subheader("Gambaran Performa Kognitif Sampel")
        cog_stats = (
            df[["Stroop_Task_Reaction_Time", "N_Back_Accuracy", "PVT_Reaction_Time"]]
            .describe()
            .T[["mean", "50%", "min", "max"]]
            .rename(
                index={
                    "Stroop_Task_Reaction_Time": "Kecepatan Fokus Stroop (detik)",
                    "N_Back_Accuracy": "Akurasi Memori Kerja N-Back (%)",
                    "PVT_Reaction_Time": "Kecepatan Reaksi PVT (ms)",
                },
                columns={"mean": "Rata-rata", "50%": "Median", "min": "Minimum", "max": "Maksimum"},
            )
        )
        st.dataframe(cog_stats.round(2), use_container_width=True)

    st.warning(
        "**Catatan Penting:** Data pembanding berasal dari 60 partisipan sehingga bersifat gambaran awal, "
        "tidak membuktikan sebab-akibat langsung, dan **bukan merupakan diagnosis medis**."
    )


def _render_dataset_explorer(df: pd.DataFrame, is_lecturer_mode: bool) -> None:
    st.header("Eksplorasi Data Penelitian")
    st.dataframe(df.head(20), use_container_width=True)

    if is_lecturer_mode:
        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Tipe Data & Missing Values")
            schema_df = pd.DataFrame(
                {
                    "Kolom": df.columns,
                    "Tipe Data": [str(t) for t in df.dtypes],
                    "Missing": [int(df[c].isna().sum()) for c in df.columns],
                }
            )
            st.dataframe(schema_df, use_container_width=True)
        with c2:
            st.subheader("Statistik Deskriptif Numerik")
            st.dataframe(df.describe().T.round(2), use_container_width=True)

    st.subheader("Grafik Sebaran Data")
    numeric_cols = [c for c in df.select_dtypes(include="number").columns if c != "Participant_ID"]
    friendly_col_names = {
        "Sleep_Hours": "Lama Tidur per Malam (jam)",
        "Sleep_Quality_Score": "Skor Kualitas Tidur",
        "Daytime_Sleepiness": "Tingkat Kantuk Siang Hari",
        "Stroop_Task_Reaction_Time": "Kecepatan Fokus (Tes Stroop)",
        "N_Back_Accuracy": "Akurasi Memori Kerja (Tes N-Back %)",
        "Emotion_Regulation_Score": "Skor Pengelolaan Emosi",
        "PVT_Reaction_Time": "Kecepatan Reaksi Kewaspadaan (Tes PVT)",
        "Age": "Usia (tahun)",
        "BMI": "Indeks Massa Tubuh (BMI)",
        "Caffeine_Intake": "Konsumsi Kafein Harian",
        "Physical_Activity_Level": "Tingkat Aktivitas Fisik",
        "Stress_Level": "Tingkat Stres",
    }
    selected_col = st.selectbox(
        "Pilih aspek yang ingin dilihat sebarannya:",
        numeric_cols,
        format_func=lambda c: c if is_lecturer_mode else friendly_col_names.get(c, c),
    )
    label_x = selected_col if is_lecturer_mode else friendly_col_names.get(selected_col, selected_col)
    hist_chart = (
        alt.Chart(df)
        .mark_bar(color=ACCENT_TEAL)
        .encode(
            x=alt.X(f"{selected_col}:Q", bin=alt.Bin(maxbins=15), title=label_x),
            y=alt.Y("count()", title="Jumlah Partisipan"),
            tooltip=["count()"],
        )
        .properties(title=f"Sebaran {label_x}", height=360)
    )
    st.altair_chart(hist_chart, use_container_width=True)


def _evaluate_sleep_items(sleep_res: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:
    sp = sleep_res.get("sleep_profile", {})
    sh = sp.get("Sleep_Hours")
    sq = sp.get("Sleep_Quality_Score")
    ds = sp.get("Daytime_Sleepiness")

    items: list[tuple[str, str]] = []
    has_negative = False

    if sh is not None:
        sh_f = float(sh)
        if sh_f < 6.0:
            items.append((f"Durasi tidur Anda {sh_f:.1f} jam/malam — tergolong kurang dari kebutuhan ideal (7–9 jam).", "neg"))
            has_negative = True
        elif sh_f <= 9.0:
            items.append((f"Durasi tidur Anda {sh_f:.1f} jam/malam — sudah cukup dan berada di rentang sehat.", "pos"))
        else:
            items.append((f"Durasi tidur Anda {sh_f:.1f} jam/malam — tergolong panjang (>9 jam).", "neg"))
            has_negative = True

    if sq is not None:
        sq_f = float(sq)
        if sq_f <= 5:
            items.append((f"Kualitas tidur Anda tergolong baik dan nyenyak (skor {sq_f:.0f}/21).", "pos"))
        else:
            items.append((f"Kualitas tidur Anda perlu diperbaiki karena sering kurang nyenyak (skor {sq_f:.0f}/21).", "neg"))
            has_negative = True

    if ds is not None:
        ds_f = float(ds)
        if ds_f <= 10:
            items.append((f"Tingkat kantuk di siang hari dalam batas normal (skor {ds_f:.0f}/24).", "pos"))
        else:
            items.append((f"Kantuk di siang hari tergolong tinggi dan berpotensi mengganggu fokus (skor {ds_f:.0f}/24).", "neg"))
            has_negative = True

    tone = "neg" if has_negative else "pos"
    return items, tone


def _evaluate_lifestyle_items(life_res: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:
    lp = life_res.get("lifestyle_profile", {})
    pc = life_res.get("psychological_context", {})
    caf = lp.get("Caffeine_Intake")
    act = lp.get("Physical_Activity_Level")
    st_lvl = pc.get("Stress_Level")
    er = pc.get("Emotion_Regulation_Score")

    items: list[tuple[str, str]] = []
    has_negative = False

    if caf is not None:
        caf_f = float(caf)
        if caf_f >= 4:
            items.append((f"Konsumsi kafein Anda tinggi ({caf_f:.0f} gelas/hari) — berisiko mengganggu tidur malam.", "neg"))
            has_negative = True
        elif caf_f >= 1:
            items.append((f"Konsumsi kafein masih dalam batas wajar ({caf_f:.0f} gelas/hari).", "pos"))
        else:
            items.append(("Tidak mengonsumsi kafein harian (0 gelas/hari) — aman bagi kualitas tidur.", "pos"))

    if act is not None:
        act_f = float(act)
        if act_f >= 6:
            items.append((f"Aktivitas fisik Anda tergolong aktif dan rutin (skor {act_f:.0f}/10).", "pos"))
        elif act_f >= 4:
            items.append((f"Aktivitas fisik Anda cukup baik (skor {act_f:.0f}/10).", "pos"))
        else:
            items.append((f"Aktivitas fisik Anda masih kurang (skor {act_f:.0f}/10) — disarankan lebih rutin bergerak.", "neg"))
            has_negative = True

    if st_lvl is not None:
        st_f = float(st_lvl)
        if st_f <= 13:
            items.append((f"Tingkat stres Anda rendah dan terkendali (skor {st_f:.0f}/40).", "pos"))
        elif st_f <= 26:
            items.append((f"Tingkat stres berada pada kategori sedang (skor {st_f:.0f}/40).", "neutral"))
        else:
            items.append((f"Tingkat stres Anda tinggi (skor {st_f:.0f}/40) — perlu manajemen stres lebih baik.", "neg"))
            has_negative = True

    if er is not None:
        er_f = float(er)
        if er_f >= 35:
            items.append((f"Pengelolaan emosi tergolong cukup baik hingga baik (skor {er_f:.0f}).", "pos"))
        else:
            items.append((f"Pengelolaan emosi saat tertekan masih perlu dilatih (skor {er_f:.0f}).", "neg"))
            has_negative = True

    tone = "neg" if has_negative else "pos"
    return items, tone


def _evaluate_cognitive_items(att_res: dict[str, Any], mem_res: dict[str, Any]) -> tuple[list[tuple[str, str]], str]:
    items: list[tuple[str, str]] = []
    has_negative = False

    stroop_act = att_res.get("attention_assessment", {}).get("actual_measurement")
    pvt_act = att_res.get("alertness_assessment", {}).get("actual_measurement")
    nback_act = mem_res.get("working_memory_assessment", {}).get("actual_measurement")

    stroop_pred = att_res.get("model_prediction", {}).get("Stroop_Task_Reaction_Time", {}).get("predicted_value")
    pvt_pred = att_res.get("model_prediction", {}).get("PVT_Reaction_Time", {}).get("predicted_value")
    nback_pred = mem_res.get("model_prediction", {}).get("N_Back_Accuracy", {}).get("predicted_value")

    if stroop_act is not None:
        val = float(stroop_act)
        if val <= 3.25:
            items.append((f"Fokus & konsentrasi (Tes Stroop): {val:.2f} detik — lebih cepat dari rata-rata sampel.", "pos"))
        else:
            items.append((f"Fokus & konsentrasi (Tes Stroop): {val:.2f} detik — lebih lambat dari rata-rata sampel.", "neg"))
            has_negative = True
    else:
        items.append((f"Perkiraan fokus & konsentrasi (berdasar pola tidur & gaya hidup): sekitar {stroop_pred} detik.", "neutral"))

    if pvt_act is not None:
        val = float(pvt_act)
        if val <= 332.5:
            items.append((f"Kecepatan reaksi kewaspadaan (Tes PVT): {val:.1f} ms — responsif di atas rata-rata sampel.", "pos"))
        else:
            items.append((f"Kecepatan reaksi kewaspadaan (Tes PVT): {val:.1f} ms — lebih lambat dari rata-rata sampel.", "neg"))
            has_negative = True
    else:
        items.append((f"Perkiraan kecepatan reaksi kewaspadaan: sekitar {pvt_pred} milidetik.", "neutral"))

    if nback_act is not None:
        val = float(nback_act)
        if val >= 75.0:
            items.append((f"Memori kerja (Tes N-Back): {val:.1f}% akurat — baik (di atas rata-rata sampel).", "pos"))
        else:
            items.append((f"Memori kerja (Tes N-Back): {val:.1f}% akurat — di bawah rata-rata sampel.", "neg"))
            has_negative = True
    else:
        items.append((f"Perkiraan akurasi memori kerja: sekitar {nback_pred}%.", "neutral"))

    tone = "neg" if has_negative else ("pos" if any(t == "pos" for _, t in items) else "neutral")
    return items, tone


def _render_individual_assessment(df: pd.DataFrame, is_lecturer_mode: bool) -> None:
    st.header("Penilaian & Prediksi Kognitif Individu")
    mode = st.radio(
        "Pilih sumber data yang ingin diproses:",
        ["Isi Data Saya Sendiri", "Pilih Contoh Partisipan dari Dataset"],
        horizontal=True,
    )

    input_record: dict[str, Any] = {}
    if mode == "Pilih Contoh Partisipan dari Dataset":
        pid = st.selectbox("Pilih Nomor Partisipan:", df["Participant_ID"].tolist())
        input_record = df[df["Participant_ID"] == pid].iloc[0].to_dict()
    else:
        st.markdown("Jawab pertanyaan singkat berikut sesuai kebiasaan Anda akhir-akhir ini:")
        col1, col2 = st.columns(2)
        with col1:
            sleep_hours = st.slider(
                "Rata-rata lama tidur Anda per malam (jam):",
                min_value=2.0,
                max_value=12.0,
                value=6.0,
                step=0.5,
            )
            sleep_quality_label = st.selectbox(
                "Bagaimana kualitas tidur Anda akhir-akhir ini?",
                list(SLEEP_QUALITY_OPTIONS.keys()),
                index=1,
            )
            sleepiness_label = st.selectbox(
                "Seberapa sering Anda merasa mengantuk di siang hari?",
                list(SLEEPINESS_OPTIONS.keys()),
                index=1,
            )
            caffeine = st.slider(
                "Berapa gelas/cangkir minuman berkafein per hari (kopi, teh, minuman energi)?",
                min_value=0,
                max_value=6,
                value=2,
            )
            activity_label = st.selectbox(
                "Seberapa rutin Anda berolahraga atau beraktivitas fisik?",
                list(ACTIVITY_OPTIONS.keys()),
                index=1,
            )

        with col2:
            stress_label = st.selectbox(
                "Bagaimana tingkat stres Anda dalam sebulan terakhir?",
                list(STRESS_OPTIONS.keys()),
                index=1,
            )
            emotion_label = st.selectbox(
                "Seberapa baik Anda mengelola emosi saat sedang tertekan?",
                list(EMOTION_OPTIONS.keys()),
                index=1,
            )
            age = st.number_input("Usia Anda (tahun):", min_value=15, max_value=90, value=22)
            gender_label = st.radio("Jenis Kelamin:", ["Laki-laki", "Perempuan"], horizontal=True)
            c_tb, c_bb = st.columns(2)
            with c_tb:
                height_cm = st.number_input("Tinggi Badan (cm):", min_value=120, max_value=220, value=168)
            with c_bb:
                weight_kg = st.number_input("Berat Badan (kg):", min_value=30, max_value=180, value=62)

        bmi_calc = round(float(weight_kg) / ((float(height_cm) / 100.0) ** 2), 2)

        with st.expander("Opsional: Saya sudah pernah mengikuti tes konsentrasi / memori"):
            include_actual = st.checkbox("Sertakan hasil tes kognitif saya", value=False)
            stroop_act = (
                st.number_input("Waktu respons tes fokus warna-kata / Stroop (detik):", 0.5, 10.0, 3.2, 0.1)
                if include_actual
                else None
            )
            nback_act = (
                st.number_input("Tingkat ketepatan tes memori kerja / N-Back (%):", 0.0, 100.0, 75.0, 0.5)
                if include_actual
                else None
            )
            pvt_act = (
                st.number_input("Kecepatan reaksi tes kewaspadaan / PVT (milidetik):", 100.0, 1000.0, 330.0, 5.0)
                if include_actual
                else None
            )

        input_record = {
            "Sleep_Hours": float(sleep_hours),
            "Sleep_Quality_Score": SLEEP_QUALITY_OPTIONS[sleep_quality_label],
            "Daytime_Sleepiness": SLEEPINESS_OPTIONS[sleepiness_label],
            "Caffeine_Intake": int(caffeine),
            "Physical_Activity_Level": ACTIVITY_OPTIONS[activity_label],
            "Stress_Level": STRESS_OPTIONS[stress_label],
            "Emotion_Regulation_Score": EMOTION_OPTIONS[emotion_label],
            "Age": int(age),
            "Gender": "Male" if gender_label == "Laki-laki" else "Female",
            "BMI": bmi_calc,
            "Stroop_Task_Reaction_Time": stroop_act,
            "N_Back_Accuracy": nback_act,
            "PVT_Reaction_Time": pvt_act,
        }

    if is_lecturer_mode:
        with st.expander("Payload Input yang Terpanggil / Akan Diproses ke LangGraph (`input_record`)", expanded=True):
            st.code(json.dumps(input_record, indent=2), language="json")

    if st.button("Jalankan Analisis & Prediksi SleepMind", type="primary"):
        with st.spinner("Enam agent sedang memproses data Anda..."):
            st.session_state["last_workflow_result"] = run_sleepmind_workflow(input_record)

    state = st.session_state.get("last_workflow_result")
    if not state:
        st.info("Klik tombol **Jalankan Analisis & Prediksi SleepMind** untuk memproses dan melihat hasil.")
        return

    sleep_res = state.get("sleep_analysis", {})
    life_res = state.get("lifestyle_analysis", {})
    att_res = state.get("attention_analysis", {})
    mem_res = state.get("memory_analysis", {})
    integ_res = state.get("cognitive_integration", {})

    if not is_lecturer_mode:
        sleep_items, sleep_tone = _evaluate_sleep_items(sleep_res)
        life_items, life_tone = _evaluate_lifestyle_items(life_res)
        cog_items, cog_tone = _evaluate_cognitive_items(att_res, mem_res)

        c1, c2 = st.columns(2)
        with c1:
            _render_status_card(
                "1. Hasil Analisis Pola Tidur",
                sleep_items,
                overall_tone=sleep_tone,
                badge="Perlu Perhatian" if sleep_tone == "neg" else "Kondisi Baik",
            )
        with c2:
            _render_status_card(
                "2. Hasil Analisis Gaya Hidup & Stres",
                life_items,
                overall_tone=life_tone,
                badge="Perlu Perhatian" if life_tone == "neg" else "Kondisi Baik",
            )

        _render_status_card(
            "3. Hasil Penilaian & Prediksi Kognitif",
            cog_items,
            overall_tone=cog_tone,
            badge="Perlu Perhatian" if cog_tone == "neg" else ("Baik" if cog_tone == "pos" else "Estimasi Referensi"),
        )

        cluster_info = integ_res.get("integrated_cognitive_profile", {}).get("sleep_lifestyle_cluster", {})
        cluster_items = [
            ("Seluruh temuan tidur, gaya hidup, dan profil kognitif Anda telah digabungkan.", "neutral"),
        ]
        if cluster_info.get("available"):
            cluster_items.append(
                (
                    f"Pola Anda paling mirip dengan Kelompok Profil #{int(cluster_info.get('cluster_id', 0)) + 1} "
                    f"(dari {cluster_info.get('cluster_size')} partisipan pembanding).",
                    "neutral",
                )
            )
        _render_status_card("4. Kesimpulan Profil Terintegrasi", cluster_items, overall_tone="neutral", badge="Integrasi Selesai")
        st.caption(
            "Catatan: Warna hijau menandakan kondisi dalam batas baik, sedangkan warna merah menandakan aspek yang perlu perhatian lebih."
        )
    else:
        st.subheader("Input State yang Diproses (`input_record` setelah sanitasi)")
        st.code(json.dumps(state.get("input_record", {}), indent=2), language="json")

        c1, c2 = st.columns(2)
        with c1:
            st.subheader("Output Agent 1 (Sleep Pattern Analyst)")
            st.json(sleep_res)
        with c2:
            st.subheader("Output Agent 2 (Lifestyle & Psychological Analyst)")
            st.json(life_res)

        st.subheader("Perbandingan Pengukuran Aktual vs Prediksi Model ML (Agent 3 & 4)")
        stroop_pred = att_res.get("model_prediction", {}).get("Stroop_Task_Reaction_Time", {})
        pvt_pred = att_res.get("model_prediction", {}).get("PVT_Reaction_Time", {})
        nback_pred = mem_res.get("model_prediction", {}).get("N_Back_Accuracy", {})

        comp_df = pd.DataFrame(
            [
                {
                    "Indikator Kognitif": "Stroop_Task_Reaction_Time",
                    "Nilai Aktual": att_res.get("attention_assessment", {}).get("actual_measurement"),
                    "Prediksi Model ML": stroop_pred.get("predicted_value"),
                    "Model Dipakai": stroop_pred.get("deployed_model"),
                    "Status": stroop_pred.get("status"),
                },
                {
                    "Indikator Kognitif": "PVT_Reaction_Time",
                    "Nilai Aktual": att_res.get("alertness_assessment", {}).get("actual_measurement"),
                    "Prediksi Model ML": pvt_pred.get("predicted_value"),
                    "Model Dipakai": pvt_pred.get("deployed_model"),
                    "Status": pvt_pred.get("status"),
                },
                {
                    "Indikator Kognitif": "N_Back_Accuracy",
                    "Nilai Aktual": mem_res.get("working_memory_assessment", {}).get("actual_measurement"),
                    "Prediksi Model ML": nback_pred.get("predicted_value"),
                    "Model Dipakai": nback_pred.get("deployed_model"),
                    "Status": nback_pred.get("status"),
                },
            ]
        )
        st.dataframe(comp_df, use_container_width=True)


def _render_general_architecture_page() -> None:
    st.header("Cara Kerja Sistem (Alur Umum Multi-Agent)")
    st.markdown(
        "Halaman ini menjelaskan **alur umum bagaimana 6 agent bekerja** sebelum Anda menjalankan prediksi individual:"
    )
    _render_status_card(
        "Tahapan Orkestrasi SleepMind",
        [
            ("Tahap 1 — Validasi Input: Memastikan data tidur dan gaya hidup lengkap dan wajar.", "neutral"),
            ("Tahap 2 — Analisis Paralel Awal: Agent 1 (Pola Tidur) dan Agent 2 (Gaya Hidup & Stres) bekerja bersamaan.", "neutral"),
            ("Tahap 3 — Analisis Paralel Kognitif: Agent 3 (Perhatian & Kewaspadaan) dan Agent 4 (Memori Kerja) memproses skor & model ML.", "neutral"),
            ("Tahap 4 — Integrasi & Kontrol Ulang: Agent 5 menggabungkan seluruh hasil dan meminta analisis ulang jika ada data yang kurang konsisten.", "neutral"),
            ("Tahap 5 — Rekomendasi Edukatif: Agent 6 menyusun saran kebiasaan tidur sehat yang mudah dipahami.", "pos"),
        ],
        overall_tone="neutral",
        badge="Arsitektur Umum",
    )


def _render_workflow_trace_page(is_lecturer_mode: bool) -> None:
    st.header("Alur Kerja & Trace Eksekusi LangGraph")
    state = st.session_state.get("last_workflow_result")

    if is_lecturer_mode:
        st.markdown("Diagram graph di bawah dihasilkan langsung dari objek `StateGraph` LangGraph yang dikompilasi:")
        mermaid_code = get_workflow_mermaid()
        with st.expander("Lihat Definisi Graph Mermaid LangGraph (Aktual)", expanded=True):
            st.code(mermaid_code, language="mermaid")

    if not state:
        st.info("Jalankan proses pada halaman **Penilaian & Prediksi Individu** untuk melihat trace eksekusi nyata.")
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Routing Decision", state.get("routing_decision", "-"))
    c2.metric("Retry Count (Feedback Loop)", state.get("retry_count", 0))
    c3.metric("Errors", len(state.get("errors", [])))

    st.subheader("Trace Eksekusi Orkestrasi")
    trace = state.get("agent_trace", [])
    if trace:
        st.dataframe(pd.DataFrame(trace), use_container_width=True)

    st.subheader("Output Terstruktur Setiap Agent (JSON)")
    tabs = st.tabs(
        [
            "Agent 1 (Sleep)",
            "Agent 2 (Lifestyle)",
            "Agent 3 (Attention)",
            "Agent 4 (Memory)",
            "Agent 5 (Integration)",
            "Agent 6 (Recommendation)",
        ]
    )
    keys = [
        "sleep_analysis",
        "lifestyle_analysis",
        "attention_analysis",
        "memory_analysis",
        "cognitive_integration",
        "recommendation",
    ]
    for tab, key in zip(tabs, keys):
        with tab:
            st.json(state.get(key, {}))


def _render_model_evaluation(summary: dict[str, Any], is_lecturer_mode: bool) -> None:
    st.header("Evaluasi Model Machine Learning")
    targets = summary.get("targets", {})
    if not targets:
        st.error("Ringkasan model belum tersedia.")
        return

    selected_target = st.selectbox("Pilih Target Prediksi Kognitif:", list(targets.keys()))
    info = targets[selected_target]

    if is_lecturer_mode:
        st.markdown(f"**Strategi Validasi:** {info['validation_strategy']} | **Sampel:** `n={info['n_samples']}`")
        st.markdown(f"**Fitur Masukan (Tanpa Leakage):** `{', '.join(info['features'])}`")
        st.info(f"**Model Terpilih:** `{info['deployed_model']}` (`{info['status']}`) — {info['limitation_note']}")
    else:
        _render_status_card(
            f"Ringkasan Kinerja Model untuk {selected_target}",
            [
                (f"Model diuji menggunakan data {info['n_samples']} partisipan dengan metode validasi silang (5-Fold Cross-Validation).", "neutral"),
                ("Karena ukuran sampel masih kecil (60 orang), hasil prediksi bersifat perkiraan awal dan bukan pengganti tes langsung.", "neg"),
            ],
            overall_tone="neutral",
            badge="Transparansi Akurasi",
        )

    cand_df = pd.DataFrame(info["candidate_models"]).T.reset_index().rename(columns={"index": "Model"})
    st.dataframe(cand_df, use_container_width=True)

    oof = info.get("oof_comparison", {})
    if oof.get("y_true") and oof.get("y_pred"):
        plot_df = pd.DataFrame({"Aktual": oof["y_true"], "Prediksi": oof["y_pred"]})
        min_v = float(min(min(oof["y_true"]), min(oof["y_pred"])))
        max_v = float(max(max(oof["y_true"]), max(oof["y_pred"])))
        line_df = pd.DataFrame({"Aktual": [min_v, max_v], "Prediksi": [min_v, max_v]})
        scatter = (
            alt.Chart(plot_df)
            .mark_circle(size=80, opacity=0.85, color=ACCENT_TEAL)
            .encode(
                x=alt.X("Aktual:Q", title=f"Nilai Aktual ({selected_target})"),
                y=alt.Y("Prediksi:Q", title=f"Perkiraan Model ({info['best_non_dummy_model']})"),
                tooltip=["Aktual", "Prediksi"],
            )
        )
        ideal_line = (
            alt.Chart(line_df)
            .mark_line(color=ACCENT_BLUE, strokeDash=[4, 4])
            .encode(x="Aktual:Q", y="Prediksi:Q")
        )
        st.altair_chart(
            (scatter + ideal_line).properties(
                title=f"Perbandingan Nilai Aktual vs Perkiraan Model: {selected_target}",
                height=380,
            ),
            use_container_width=True,
        )

    cl = summary.get("clustering", {})
    if cl:
        st.subheader("Pengelompokan Profil Tidur & Gaya Hidup (K-Means)")
        if is_lecturer_mode:
            st.write(
                f"Algoritma: `{cl['algorithm']}` | Silhouette Score: `{cl['silhouette_score']}` | "
                f"Ukuran Klaster: `{cl['cluster_sizes']}`"
            )
        else:
            st.write("Sistem mengelompokkan partisipan menjadi 2 kelompok profil berdasarkan kemiripan pola tidur dan gaya hidup:")
        st.dataframe(pd.DataFrame(cl["cluster_centroids"]).T, use_container_width=True)


def _render_final_recommendation(is_lecturer_mode: bool) -> None:
    st.header("Rekomendasi Akhir untuk Anda")
    state = st.session_state.get("last_workflow_result")
    if not state:
        st.info("Silakan jalankan analisis pada halaman **Penilaian & Prediksi Individu** terlebih dahulu.")
        return

    rec = state.get("recommendation", {})
    integ = state.get("cognitive_integration", {})

    _render_status_card(
        "Ringkasan Kondisi Anda",
        [(rec.get("summary", "-"), "neutral")],
        overall_tone="neutral",
        badge="Ringkasan Agent 6",
    )

    if is_lecturer_mode:
        st.caption(f"Mode generasi ringkasan: `{rec.get('generation_mode', '-')}`")
        st.subheader("Observasi Lintas Domain (Agent 5)")
        for obs in integ.get("cross_domain_observations", []):
            st.write(f"- {obs}")

    st.subheader("Saran Kebiasaan yang Bisa Diterapkan")
    recs = rec.get("recommendations", [])
    is_maintenance_only = len(recs) == 1 and "Pertahankan" in recs[0]
    for item in recs:
        if is_maintenance_only:
            st.success(item)
        else:
            st.error(item)

    if is_lecturer_mode and rec.get("supporting_observations"):
        st.subheader("Variabel Pendukung")
        for s in rec["supporting_observations"]:
            st.write(f"- {s}")

    st.warning(rec.get("safety_note", ""))


def main() -> None:
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    settings = get_settings()

    try:
        df, dataset_path, audit_info = _load_data_and_audit()
    except Exception as exc:
        st.error(f"Gagal memuat dataset: {exc}")
        return

    summary = _ensure_models_trained(df)

    st.sidebar.title("Navigasi SleepMind")
    view_mode = st.sidebar.radio(
        "Mode Tampilan:",
        ["Pengguna Umum (Awam)", "Teknis / Presentasi Dosen"],
    )
    is_lecturer_mode = view_mode == "Teknis / Presentasi Dosen"

    st.sidebar.divider()
    if is_lecturer_mode:
        pages = [
            "1. Ringkasan Utama",
            "2. Eksplorasi Dataset",
            "3. Evaluasi Model AI",
            "4. Penilaian & Prediksi Individu",
            "5. Alur Kerja & Trace Orkestrasi",
            "6. Rekomendasi Akhir",
        ]
    else:
        pages = [
            "1. Ringkasan Utama",
            "2. Cara Kerja Sistem (Alur Umum)",
            "3. Penilaian & Prediksi Individu",
            "4. Rekomendasi Akhir",
            "Ref: Eksplorasi Dataset",
            "Ref: Evaluasi Model AI",
        ]

    page = st.sidebar.radio("Pilih Halaman:", pages)

    st.sidebar.divider()
    if settings.has_llm_key:
        model_name = settings.groq_model if settings.llm_provider == "groq" else settings.openai_model
        st.sidebar.success(f"AI yang digunakan: **{settings.llm_provider.upper()}** (`{model_name}`)")
    else:
        st.sidebar.warning("AI yang digunakan: **Fallback Deterministik** (API key belum diatur)")

    if page == "1. Ringkasan Utama":
        _render_overview(df, dataset_path, audit_info, is_lecturer_mode)
    elif page == "2. Cara Kerja Sistem (Alur Umum)":
        _render_general_architecture_page()
    elif page in ("2. Eksplorasi Dataset", "Ref: Eksplorasi Dataset"):
        _render_dataset_explorer(df, is_lecturer_mode)
    elif page in ("3. Penilaian & Prediksi Individu", "4. Penilaian & Prediksi Individu"):
        _render_individual_assessment(df, is_lecturer_mode)
    elif page == "5. Alur Kerja & Trace Orkestrasi":
        _render_workflow_trace_page(is_lecturer_mode)
    elif page in ("3. Evaluasi Model AI", "Ref: Evaluasi Model AI"):
        _render_model_evaluation(summary, is_lecturer_mode)
    elif page in ("4. Rekomendasi Akhir", "6. Rekomendasi Akhir"):
        _render_final_recommendation(is_lecturer_mode)


if __name__ == "__main__":
    main()
