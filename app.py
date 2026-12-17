from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.neighbors import KNeighborsRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
import streamlit as st

st.set_page_config(
    page_title="Gold Decision Dashboard | Lab Data Sains",
    page_icon="🪙",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ===================== CUSTOM CSS (LIGHT & GOLD EXECUTIVE THEME) =====================
st.markdown(
    """
    <style>
    /* Latar belakang utama lembut & terang */
    .stApp {
        background-color: #FBF9F5;
        color: #1F2937;
    }

    /* Hero Banner */
    .hero-box {
        background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 55%, #FDE68A 100%);
        border: 1px solid #F59E0B44;
        border-radius: 16px;
        padding: 1.5rem 2rem;
        margin-bottom: 1.25rem;
        box-shadow: 0 4px 16px rgba(180, 83, 9, 0.08);
    }
    .hero-badge {
        display: inline-block;
        background-color: #B45309;
        color: #FFFFFF;
        font-size: 0.75rem;
        font-weight: 600;
        padding: 0.25rem 0.75rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        margin-bottom: 0.6rem;
    }
    .hero-title {
        font-size: 1.9rem;
        font-weight: 800;
        color: #78350F;
        margin: 0 0 0.35rem 0;
        line-height: 1.2;
    }
    .hero-sub {
        font-size: 0.98rem;
        color: #4B5563;
        margin: 0;
    }

    /* Kartu KPI (st.metric) */
    div[data-testid="stMetric"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-top: 4px solid #D97706;
        border-radius: 12px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 2px 10px rgba(17, 24, 39, 0.04);
    }
    div[data-testid="stMetricLabel"] > div {
        font-weight: 600;
        color: #6B7280;
        font-size: 0.85rem;
    }
    div[data-testid="stMetricValue"] > div {
        color: #111827;
        font-weight: 700;
    }

    /* Tabs modern */
    button[data-baseweb="tab"] {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 10px;
        padding: 0.55rem 1rem;
        margin-right: 0.4rem;
        font-weight: 600;
        color: #4B5563;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background-color: #FEF3C7;
        border-color: #D97706;
        color: #92400E;
    }

    /* Kartu Konten & Rekomendasi */
    .section-card {
        background-color: #FFFFFF;
        border: 1px solid #E5E7EB;
        border-radius: 14px;
        padding: 1.25rem 1.4rem;
        box-shadow: 0 2px 10px rgba(17, 24, 39, 0.04);
        margin-bottom: 1rem;
    }
    .decision-card {
        border-radius: 16px;
        padding: 1.4rem 1.6rem;
        margin-bottom: 1rem;
        box-shadow: 0 4px 14px rgba(17, 24, 39, 0.06);
    }
    .decision-buy {
        background: linear-gradient(135deg, #ECFDF5 0%, #D1FAE5 100%);
        border: 1px solid #10B981;
        color: #065F46;
    }
    .decision-hold {
        background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);
        border: 1px solid #3B82F6;
        color: #1E40AF;
    }
    .decision-warn {
        background: linear-gradient(135deg, #FFFBEB 0%, #FEF3C7 100%);
        border: 1px solid #F59E0B;
        color: #92400E;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "files" if (BASE_DIR / "files").exists() else BASE_DIR / "file"


@st.cache_data
def load_data():
    prices = pd.read_csv(DATA_DIR / "harga_dan_faktor_yahoo.csv", parse_dates=["Date"])
    changes = pd.read_csv(DATA_DIR / "perubahan_harian_yahoo.csv", parse_dates=["Date"])
    corr = pd.read_csv(DATA_DIR / "korelasi_faktor_emas.csv")
    prices = prices.sort_values("Date").reset_index(drop=True)
    changes = changes.sort_values("Date").reset_index(drop=True)
    return prices, changes, corr


@st.cache_resource
def train_predictive_model(prices: pd.DataFrame, changes: pd.DataFrame):
    """Melatih model Random Forest berbasis lag features (tanpa data leakage) dengan split kronologis 80/20."""
    df = pd.merge(
        prices[["Date", "Emas"]],
        changes,
        on="Date",
        how="inner",
    ).sort_values("Date").reset_index(drop=True)

    factor_cols = [
        "DXY (indeks dolar AS)",
        "Yield Treasury AS 10 tahun",
        "VIX (indeks volatilitas)",
        "S&P 500",
        "Minyak WTI",
    ]
    for col in factor_cols:
        if col == "Yield Treasury AS 10 tahun":
            df[col] = df[col].clip(-0.5, 0.5)
        else:
            df[col] = df[col].clip(-20.0, 20.0)

    df["target_next_pct"] = df["Perubahan Emas (%)"].shift(-1)
    df["target_next_price"] = df["Emas"].shift(-1)

    df["emas_ma20_ratio"] = (df["Emas"] / df["Emas"].rolling(20).mean()) - 1
    df["emas_ma50_ratio"] = (df["Emas"] / df["Emas"].rolling(50).mean()) - 1
    df["emas_vol_10d"] = df["Perubahan Emas (%)"].rolling(10).std()
    df["emas_lag1"] = df["Perubahan Emas (%)"].shift(1)
    df["emas_lag2"] = df["Perubahan Emas (%)"].shift(2)

    feature_cols = [
        "Perubahan Emas (%)",
        "emas_lag1",
        "emas_lag2",
        "emas_ma20_ratio",
        "emas_ma50_ratio",
        "emas_vol_10d",
        *factor_cols,
    ]

    model_df = df.dropna(subset=feature_cols + ["target_next_pct", "target_next_price"]).copy()

    split_idx = int(len(model_df) * 0.8)
    train_df = model_df.iloc[:split_idx]
    test_df = model_df.iloc[split_idx:].copy()

    model = RandomForestRegressor(
        n_estimators=200,
        max_depth=6,
        min_samples_leaf=10,
        random_state=42,
        n_jobs=-1,
    )
    model.fit(train_df[feature_cols], train_df["target_next_pct"])

    pred_pct = model.predict(test_df[feature_cols])
    test_df["pred_pct"] = pred_pct
    test_df["pred_price"] = test_df["Emas"] * (1 + test_df["pred_pct"] / 100.0)

    mae_price = mean_absolute_error(test_df["target_next_price"], test_df["pred_price"])
    rmse_price = float(np.sqrt(mean_squared_error(test_df["target_next_price"], test_df["pred_price"])))
    dir_acc = float(
        np.mean((test_df["pred_pct"] >= 0) == (test_df["target_next_pct"] >= 0)) * 100
    )

    latest_row = df.dropna(subset=feature_cols).iloc[-1]
    latest_features = latest_row[feature_cols].to_frame().T
    next_pred_pct = float(model.predict(latest_features)[0])
    next_pred_price = float(latest_row["Emas"] * (1 + next_pred_pct / 100.0))

    # Perbandingan dengan KNN dan Linear Regression pada data uji yang sama
    baselines = {
        "Random Forest (Dipilih)": model,
        "K-Nearest Neighbors (KNN, k=15)": make_pipeline(StandardScaler(), KNeighborsRegressor(n_neighbors=15)),
        "Linear Regression": make_pipeline(StandardScaler(), LinearRegression()),
    }
    comp_rows = []
    for name, est in baselines.items():
        if name != "Random Forest (Dipilih)":
            est.fit(train_df[feature_cols], train_df["target_next_pct"])
            p_pct = est.predict(test_df[feature_cols])
        else:
            p_pct = pred_pct
        p_price = test_df["Emas"].values * (1.0 + p_pct / 100.0)
        comp_rows.append(
            {
                "Algoritma": name,
                "MAE (USD)": round(float(mean_absolute_error(test_df["target_next_price"], p_price)), 2),
                "RMSE (USD)": round(float(np.sqrt(mean_squared_error(test_df["target_next_price"], p_price))), 2),
                "Akurasi Arah (%)": round(float(np.mean((p_pct >= 0) == (test_df["target_next_pct"].values >= 0)) * 100), 1),
            }
        )
    comparison_df = pd.DataFrame(comp_rows)

    return {
        "model": model,
        "feature_cols": feature_cols,
        "test_df": test_df,
        "mae_price": mae_price,
        "rmse_price": rmse_price,
        "dir_acc": dir_acc,
        "daily_err_std": float((test_df["target_next_pct"] - test_df["pred_pct"]).std()),
        "comparison_df": comparison_df,
        "latest_row": latest_row,
        "next_pred_pct": next_pred_pct,
        "next_pred_price": next_pred_price,
    }


def forecast_until_jan2027(prices: pd.DataFrame, changes: pd.DataFrame, ml_res: dict, scenario: str) -> pd.DataFrame:
    """Proyeksi berulang (iterative forecasting) hingga akhir Januari 2027 beserta rentang ketidakpastian."""
    scenario_map = {
        "Netral (Faktor Makro Stabil)": (0.0, 0.0, 0.0, 0.0, 0.0),
        "Optimis Emas (Dolar & Yield Melemah)": (-0.12, -0.015, 0.8, -0.1, 0.1),
        "Pesimis Emas (Dolar & Yield Menguat)": (0.12, 0.015, -0.5, 0.1, -0.1),
    }
    dxy_s, yld_s, vix_s, sp_s, wti_s = scenario_map[scenario]

    last_date = prices["Date"].iloc[-1]
    future_dates = pd.bdate_range(start=last_date + pd.Timedelta(days=1), end="2027-01-29")

    gold_hist = list(prices["Emas"].tail(60).astype(float))
    pct_hist = list(changes["Perubahan Emas (%)"].tail(60).astype(float))
    err_std = max(ml_res["daily_err_std"], 0.5)

    rows = []
    cum_var = 0.0
    for step, f_date in enumerate(future_dates, start=1):
        ma20 = float(np.mean(gold_hist[-20:]))
        ma50 = float(np.mean(gold_hist[-50:]))
        vol10 = float(np.std(pct_hist[-10:], ddof=1))

        row_feat = pd.DataFrame(
            [
                {
                    "Perubahan Emas (%)": pct_hist[-1],
                    "emas_lag1": pct_hist[-2],
                    "emas_lag2": pct_hist[-3],
                    "emas_ma20_ratio": (gold_hist[-1] / ma20) - 1.0,
                    "emas_ma50_ratio": (gold_hist[-1] / ma50) - 1.0,
                    "emas_vol_10d": vol10,
                    "DXY (indeks dolar AS)": dxy_s,
                    "Yield Treasury AS 10 tahun": yld_s,
                    "VIX (indeks volatilitas)": vix_s,
                    "S&P 500": sp_s,
                    "Minyak WTI": wti_s,
                }
            ]
        )[ml_res["feature_cols"]]

        pred_pct = float(ml_res["model"].predict(row_feat)[0])
        next_price = gold_hist[-1] * (1.0 + pred_pct / 100.0)

        # Rentang ketidakpastian melebar seiring bertambahnya hari (80% interval, z=1.28)
        cum_var += (err_std / 100.0) ** 2
        band_ratio = 1.28 * np.sqrt(cum_var)

        rows.append(
            {
                "Date": f_date,
                "Prediksi": next_price,
                "Batas_Atas": next_price * (1.0 + band_ratio),
                "Batas_Bawah": next_price * (1.0 - band_ratio),
            }
        )
        gold_hist.append(next_price)
        pct_hist.append(pred_pct)

    return pd.DataFrame(rows)


prices, changes, corr = load_data()
ml_res = train_predictive_model(prices, changes)

# ===================== SIDEBAR =====================
st.sidebar.markdown("### ⚙️ Kontrol Dashboard")
st.sidebar.caption("Atur periode data dan profil pengambil keputusan:")

min_date = prices["Date"].min().date()
max_date = prices["Date"].max().date()
date_range = st.sidebar.date_input(
    "📅 Rentang Tanggal Analisis",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

user_profile = st.sidebar.radio(
    "👤 Profil Pengambil Keputusan",
    [
        "Investor Jangka Panjang (Nabung Emas)",
        "Trader / Investor Jangka Pendek",
    ],
)

ma_window = st.sidebar.selectbox(
    "📈 Garis Tren Rata-rata",
    options=[20, 50, 200],
    index=1,
    format_func=lambda x: f"Moving Average {x} Hari",
)

st.sidebar.divider()
st.sidebar.info(
    "**Info Dataset:**\n"
    "- Periode: 2016 – 2026\n"
    "- Total: 2.752 hari bursa\n"
    "- Sumber: Yahoo Finance"
)

p_filt = prices[(prices["Date"] >= start_d) & (prices["Date"] <= end_d)].copy()
c_filt = changes[(changes["Date"] >= start_d) & (changes["Date"] <= end_d)].copy()

if p_filt.empty:
    st.warning("Tidak ada data pada rentang tanggal tersebut. Silakan perluas rentang tanggal.")
    st.stop()

p_filt["MA"] = p_filt["Emas"].rolling(ma_window).mean()

# ===================== HERO HEADER =====================
st.markdown(
    """
    <div class="hero-box">
        <span class="hero-badge">🪙 LAB DATA SAINS • DECISION SUPPORT DASHBOARD</span>
        <h1 class="hero-title">Dashboard Analisis & Pengambilan Keputusan Harga Emas</h1>
        <p class="hero-sub">
            Membantu individu maupun organisasi membaca kondisi pasar emas dari tahun 2016–2026
            melalui 4 tahap analisis: <b>Deskriptif</b>, <b>Diagnostik</b>, <b>Prediktif</b>, dan <b>Preskriptif</b>.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab0, tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📘 1. Ringkasan Data & Algoritma",
        "📊 2. Deskriptif (Apa yang Terjadi?)",
        "🔍 3. Diagnostik (Mengapa Terjadi?)",
        "🔮 4. Prediktif (Apa yang Akan Terjadi?)",
        "🧭 5. Preskriptif (Apa yang Sebaiknya Dilakukan?)",
    ]
)

# ===================== TAB 0: RINGKASAN DATA & ALGORITMA =====================
with tab0:
    st.markdown("#### Mengenal Data & Cara Kerja Dashboard")
    st.caption(
        "Halaman ini merangkum sumber data, proses pembersihan (cleaning), dan algoritma Machine Learning yang dipakai."
    )

    o1, o2, o3, o4 = st.columns(4)
    o1.metric("Periode Data", "2016 – 2026", "11 tahun data harian")
    o2.metric("Jumlah Hari Bursa", f"{len(prices):,} baris", "0 missing value")
    o3.metric("Faktor Ekonomi", "5 Variabel", "DXY, Yield, VIX, S&P, WTI")
    o4.metric("Algoritma Utama", "Random Forest", "200 Decision Trees")

    col_d1, col_d2 = st.columns(2)
    with col_d1:
        st.markdown(
            """
            <div class="section-card">
                <h4 style="margin-top:0;color:#78350F;">1. Sumber Data & Pembersihan (Cleaning)</h4>
                <ul>
                    <li><b>Sumber:</b> Yahoo Finance (<code>GC=F</code> untuk Emas berjangka dan 5 indeks/komoditas makro).</li>
                    <li><b>Penyelarasan Tanggal:</b> Zona waktu diseragamkan, duplikat dibuang, lalu digabung dengan <i>inner join</i> agar semua kolom punya tanggal bursa yang sama tanpa mengarang angka.</li>
                    <li><b>Perubahan Harian:</b> Emas, DXY, VIX, S&P 500, dan Minyak WTI dihitung dalam <code>%</code> perubahan, sedangkan <b>Yield Treasury AS 10 tahun</b> dihitung dari selisih poin persentasenya.</li>
                    <li><b>Penanganan Outlier:</b> Lonjakan ekstrem Minyak WTI April 2020 (<code>-305,97%</code> saat pandemi) dibatasi (<i>clipping</i>) khusus saat melatih model agar prediksi tetap stabil.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_d2:
        st.markdown(
            """
            <div class="section-card">
                <h4 style="margin-top:0;color:#78350F;">2. Cara Kerja Algoritma Prediksi</h4>
                <ul>
                    <li><b>Model:</b> Menggunakan <b>Random Forest Regressor</b> karena lebih tahan terhadap data ekstrem dan mampu membaca pola hubungan yang tidak linear.</li>
                    <li><b>11 Fitur Belajar:</b> Perubahan emas hari ini & 2 hari lalu (<i>lag</i>), posisi harga terhadap rata-rata 20 & 50 hari, volatilitas 10 hari, serta perubahan harian ke-5 faktor makro.</li>
                    <li><b>Pembagian Data (Tanpa Acak):</b> 80% data terlama untuk melatih model (<i>training</i>) dan 20% data terbaru untuk menguji akurasi (<i>testing</i>) agar tidak terjadi kebocoran data masa depan.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("#### Perbandingan Algoritma pada 20% Data Uji Terbaru")
    st.caption(
        "Sebagai pembanding ilmiah, tabel berikut membandingkan performa Random Forest dengan KNN dan Linear Regression pada data uji yang sama:"
    )
    st.dataframe(ml_res["comparison_df"], use_container_width=True, hide_index=True)

    with st.expander("👀 Intip 5 Baris Pertama Data Harga & Faktor"):
        st.dataframe(prices.head().round(2), use_container_width=True, hide_index=True)

# ===================== TAB 1: DESKRIPTIF =====================
with tab1:
    st.markdown("#### Gambaran Umum Pergerakan Harga Emas")
    st.caption("Merangkum kondisi harga emas historis pada rentang tanggal yang sedang dipilih.")

    last_price = p_filt["Emas"].iloc[-1]
    first_price = p_filt["Emas"].iloc[0]
    total_return = ((last_price - first_price) / first_price) * 100
    last_daily_pct = c_filt["Perubahan Emas (%)"].iloc[-1] if not c_filt.empty else 0.0
    high_price = p_filt["Emas"].max()
    low_price = p_filt["Emas"].min()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Harga Emas Terakhir", f"${last_price:,.2f}", f"{last_daily_pct:+.2f}% harian")
    k2.metric("Perubahan Total Periode", f"{total_return:+.2f}%", f"Awal ${first_price:,.2f}")
    k3.metric("Harga Tertinggi", f"${high_price:,.2f}")
    k4.metric("Harga Terendah", f"${low_price:,.2f}")

    fig_desc = go.Figure()
    fig_desc.add_trace(
        go.Scatter(
            x=p_filt["Date"],
            y=p_filt["Emas"],
            mode="lines",
            name="Harga Emas (USD/oz)",
            line=dict(color="#D97706", width=2.4),
            fill="tozeroy",
            fillcolor="rgba(217, 119, 6, 0.10)",
        )
    )
    fig_desc.add_trace(
        go.Scatter(
            x=p_filt["Date"],
            y=p_filt["MA"],
            mode="lines",
            name=f"Rata-rata {ma_window} Hari (MA{ma_window})",
            line=dict(color="#1E3A8A", width=1.8, dash="dash"),
        )
    )
    fig_desc.update_layout(
        template="plotly_white",
        title="Tren Harga Emas & Garis Rata-Rata Bergerak",
        xaxis_title="Tanggal",
        yaxis_title="Harga (USD / Troy Ounce)",
        hovermode="x unified",
        height=440,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_desc, use_container_width=True)

    with st.expander("📋 Lihat Ringkasan Statistik Tabel (Data Terpilih)"):
        summary = p_filt.drop(columns=["Date", "MA"]).describe().T[["min", "mean", "50%", "max", "std"]]
        summary.columns = ["Minimum", "Rata-rata", "Median", "Maksimum", "Std Deviasi"]
        st.dataframe(summary.round(2), use_container_width=True)

# ===================== TAB 2: DIAGNOSTIK =====================
with tab2:
    st.markdown("#### Faktor Ekonomi Penggerak Harga Emas")
    st.caption(
        "Menjelaskan keterkaitan arah gerak emas dengan 5 faktor pasar global. "
        "Catatan: korelasi menunjukkan keterkaitan pola gerak, bukan sebab-akibat mutlak."
    )

    col_left, col_right = st.columns([1.05, 1.45])
    with col_left:
        corr_sorted = corr.sort_values("Korelasi dengan perubahan emas")
        colors = ["#D97706" if v < 0 else "#2563EB" for v in corr_sorted["Korelasi dengan perubahan emas"]]
        fig_corr = go.Figure(
            go.Bar(
                x=corr_sorted["Korelasi dengan perubahan emas"],
                y=corr_sorted["Faktor"],
                orientation="h",
                marker_color=colors,
                text=[f"{v:.3f}" for v in corr_sorted["Korelasi dengan perubahan emas"]],
                textposition="outside",
            )
        )
        fig_corr.update_layout(
            template="plotly_white",
            title="Korelasi Perubahan Harian dengan Emas",
            xaxis_title="Koefisien Korelasi (-1 s/d +1)",
            xaxis=dict(range=[-0.58, 0.32]),
            height=360,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        st.info(
            "**Inti Temuan Diagnostik:**\n"
            "- **DXY (-0,387)** dan **Yield Treasury AS 10 tahun (-0,273)** berkorelasi negatif paling kuat: "
            "saat Dolar AS atau imbal hasil obligasi AS naik, emas cenderung tertekan turun.\n"
            "- **S&P 500, VIX, dan Minyak WTI** punya korelasi harian yang sangat lemah (mendekati 0)."
        )

    with col_right:
        selected_factor = st.selectbox(
            "Pilih Faktor untuk Dibandingkan dengan Harga Emas:",
            options=[
                "DXY (indeks dolar AS)",
                "Yield Treasury AS 10 tahun",
                "VIX (indeks volatilitas)",
                "S&P 500",
                "Minyak WTI",
            ],
        )

        fig_dual = make_subplots(specs=[[{"secondary_y": True}]])
        fig_dual.add_trace(
            go.Scatter(
                x=p_filt["Date"],
                y=p_filt["Emas"],
                name="Harga Emas",
                line=dict(color="#D97706", width=2.2),
            ),
            secondary_y=False,
        )
        fig_dual.add_trace(
            go.Scatter(
                x=p_filt["Date"],
                y=p_filt[selected_factor],
                name=selected_factor,
                line=dict(color="#1E3A8A", width=1.6),
            ),
            secondary_y=True,
        )
        fig_dual.update_layout(
            template="plotly_white",
            title=f"Perbandingan Emas vs {selected_factor}",
            hovermode="x unified",
            height=370,
            paper_bgcolor="#FFFFFF",
            plot_bgcolor="#FFFFFF",
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
        )
        fig_dual.update_yaxes(title_text="Harga Emas (USD)", secondary_y=False)
        fig_dual.update_yaxes(title_text=selected_factor, secondary_y=True)
        st.plotly_chart(fig_dual, use_container_width=True)

        st.caption(
            "Catatan data: Minyak WTI memiliki nilai historis ekstrem pada April 2020 (-37,63 / -305,97% harian) saat awal pandemi COVID-19."
        )

# ===================== TAB 3: PREDIKTIF =====================
with tab3:
    st.markdown("#### Proyeksi Harga Emas & Simulasi Skenario")
    st.caption(
        "Model Random Forest Regressor dilatih pada 80% data awal dan diuji pada 20% data terbaru "
        "(tanpa mengacak tanggal, hanya memakai data hari ini/sebelumnya untuk memprediksi hari berikutnya)."
    )

    m1, m2, m3, m4 = st.columns(4)
    m1.metric(
        "Prediksi Besok (t+1)",
        f"${ml_res['next_pred_price']:,.2f}",
        f"{ml_res['next_pred_pct']:+.2f}%",
    )
    m2.metric("Rata-rata Error (MAE)", f"${ml_res['mae_price']:,.2f}")
    m3.metric("RMSE Uji", f"${ml_res['rmse_price']:,.2f}")
    m4.metric("Akurasi Arah (Naik/Turun)", f"{ml_res['dir_acc']:.1f}%")

    test_df = ml_res["test_df"]
    fig_pred = go.Figure()
    fig_pred.add_trace(
        go.Scatter(
            x=test_df["Date"],
            y=test_df["target_next_price"],
            mode="lines",
            name="Harga Aktual",
            line=dict(color="#1E3A8A", width=2.2),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=test_df["Date"],
            y=test_df["pred_price"],
            mode="lines",
            name="Prediksi Model",
            line=dict(color="#D97706", width=2.0, dash="dot"),
        )
    )
    fig_pred.update_layout(
        template="plotly_white",
        title="Evaluasi Model pada 20% Data Terbaru (Aktual vs Prediksi)",
        xaxis_title="Tanggal",
        yaxis_title="Harga Emas (USD)",
        hovermode="x unified",
        height=400,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_pred, use_container_width=True)

    st.markdown("#### 🎛️ Simulasi 'Bagaimana Jika' (*What-If Analysis*)")
    st.write("Geser perkiraan perubahan faktor hari ini untuk melihat simulasi respons prediksi emas besok:")

    s1, s2, s3 = st.columns(3)
    sim_dxy = s1.slider("Perubahan DXY (%)", -3.0, 3.0, 0.0, 0.1)
    sim_yield = s2.slider("Perubahan Yield 10Y (poin %)", -0.30, 0.30, 0.0, 0.02)
    sim_vix = s3.slider("Perubahan VIX (%)", -15.0, 15.0, 0.0, 0.5)

    sim_input = ml_res["latest_row"][ml_res["feature_cols"]].to_frame().T.copy()
    sim_input["DXY (indeks dolar AS)"] = sim_dxy
    sim_input["Yield Treasury AS 10 tahun"] = sim_yield
    sim_input["VIX (indeks volatilitas)"] = sim_vix

    sim_pct = float(ml_res["model"].predict(sim_input)[0])
    sim_price = float(ml_res["latest_row"]["Emas"] * (1 + sim_pct / 100.0))
    st.success(
        f"**Hasil Simulasi:** Dengan skenario di atas, model memperkirakan emas besok berada di kisaran "
        f"**${sim_price:,.2f}** ({sim_pct:+.2f}% dari harga terakhir ${ml_res['latest_row']['Emas']:,.2f})."
    )

    st.divider()
    st.markdown("#### 📆 Proyeksi Harga Emas hingga Akhir Januari 2027")
    st.caption(
        "Proyeksi jangka menengah (~6 minggu ke depan) dihitung secara berantai dari hari ke hari. "
        "Semakin jauh ke Januari 2027, area rentang ketidakpastian (arsiran) semakin melebar secara alami."
    )

    jan_scenario = st.radio(
        "Pilih Asumsi Kondisi Ekonomi Global s/d Januari 2027:",
        [
            "Netral (Faktor Makro Stabil)",
            "Optimis Emas (Dolar & Yield Melemah)",
            "Pesimis Emas (Dolar & Yield Menguat)",
        ],
        horizontal=True,
    )

    jan_df = forecast_until_jan2027(prices, changes, ml_res, jan_scenario)
    hist_tail = prices.tail(90)

    fig_jan = go.Figure()
    fig_jan.add_trace(
        go.Scatter(
            x=hist_tail["Date"],
            y=hist_tail["Emas"],
            mode="lines",
            name="Harga Historis (90 Hari Terakhir)",
            line=dict(color="#1E3A8A", width=2.2),
        )
    )
    fig_jan.add_trace(
        go.Scatter(
            x=pd.concat([jan_df["Date"], jan_df["Date"][::-1]]),
            y=pd.concat([jan_df["Batas_Atas"], jan_df["Batas_Bawah"][::-1]]),
            fill="toself",
            fillcolor="rgba(217, 119, 6, 0.16)",
            line=dict(color="rgba(255,255,255,0)"),
            hoverinfo="skip",
            name="Rentang Estimasi (80%)",
        )
    )
    fig_jan.add_trace(
        go.Scatter(
            x=jan_df["Date"],
            y=jan_df["Prediksi"],
            mode="lines",
            name="Proyeksi s/d Jan 2027",
            line=dict(color="#D97706", width=2.5, dash="dash"),
        )
    )
    fig_jan.update_layout(
        template="plotly_white",
        title=f"Proyeksi Emas hingga Akhir Januari 2027 ({jan_scenario})",
        xaxis_title="Tanggal",
        yaxis_title="Harga Emas (USD)",
        hovermode="x unified",
        height=410,
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig_jan, use_container_width=True)

    end_jan = jan_df.iloc[-1]
    st.info(
        f"**Estimasi Akhir Januari 2027 ({end_jan['Date'].strftime('%d %b %Y')}):** "
        f"Titik proyeksi sekitar **${end_jan['Prediksi']:,.2f}** "
        f"(rentang wajar **${end_jan['Batas_Bawah']:,.2f} – ${end_jan['Batas_Atas']:,.2f}**)."
    )

# ===================== TAB 4: PRESKRIPTIF =====================
with tab4:
    st.markdown("#### Rekomendasi Keputusan Berbasis Data")
    st.caption(f"Rekomendasi otomatis disesuaikan untuk profil: **{user_profile}**.")

    latest_gold = float(prices["Emas"].iloc[-1])
    ma50_now = float(prices["Emas"].rolling(50).mean().iloc[-1])
    ma200_now = float(prices["Emas"].rolling(200).mean().iloc[-1])
    dxy_5d_pct = float(((prices["DXY (indeks dolar AS)"].iloc[-1] / prices["DXY (indeks dolar AS)"].iloc[-6]) - 1) * 100)
    vix_now = float(prices["VIX (indeks volatilitas)"].iloc[-1])
    pred_pct_now = ml_res["next_pred_pct"]

    score = 0
    reasons = []

    if latest_gold > ma200_now:
        score += 1
        reasons.append(f"Tren utama masih **menguat** (harga `${latest_gold:,.2f}` di atas rata-rata 200 hari `${ma200_now:,.2f}`).")
    else:
        score -= 1
        reasons.append(f"Tren jangka panjang **melemah** (harga di bawah rata-rata 200 hari `${ma200_now:,.2f}`).")

    if dxy_5d_pct < 0:
        score += 1
        reasons.append(f"Dolar AS (DXY) dalam 5 hari terakhir melemah `{dxy_5d_pct:+.2f}%`, sehingga mendukung kenaikan emas.")
    else:
        score -= 1
        reasons.append(f"Dolar AS (DXY) dalam 5 hari terakhir menguat `{dxy_5d_pct:+.2f}%`, sehingga berpotensi menekan emas.")

    if pred_pct_now > 0.1:
        score += 1
        reasons.append(f"Model prediktif memperkirakan peluang naik tipis besok (`{pred_pct_now:+.2f}%`).")
    elif pred_pct_now < -0.1:
        score -= 1
        reasons.append(f"Model prediktif mendeteksi potensi koreksi jangka pendek (`{pred_pct_now:+.2f}%`).")
    else:
        reasons.append(f"Model prediktif melihat pergerakan cenderung datar/sideways (`{pred_pct_now:+.2f}%`).")

    if vix_now > 25:
        reasons.append(f"Gejolak pasar (VIX) tergolong tinggi (`{vix_now:.2f}`), perlu kehati-hatian ekstra.")
    else:
        reasons.append(f"Gejolak pasar (VIX) relatif normal (`{vix_now:.2f}`).")

    if user_profile == "Investor Jangka Panjang (Nabung Emas)":
        if score >= 2:
            action = "CICIL BELI (AKUMULASI)"
            card_cls = "decision-buy"
            advice = "Cocok untuk menambah porsi tabungan emas secara bertahap (Dollar-Cost Averaging)."
        elif score >= 0:
            action = "TAHAN / BELI BERTAHAP KECIL"
            card_cls = "decision-hold"
            advice = "Pertahankan aset yang ada. Jika ingin beli, pecah dana menjadi beberapa kali pembelian agar aman."
        else:
            action = "TAHAN & TUNGGU HARGA DISKON"
            card_cls = "decision-warn"
            advice = "Sinyal jangka pendek sedang tertekan. Tahan dulu pembelian besar sampai tekanan Dolar mereda."
    else:
        if score >= 2:
            action = "PELUANG BELI JANGKA PENDEK"
            card_cls = "decision-buy"
            advice = "Momentum tren dan faktor makro sedang mendukung. Tetap pasang batas risiko (stop-loss)."
        elif score >= 0:
            action = "WAIT & SEE (TAHAN POSISI)"
            card_cls = "decision-hold"
            advice = "Arah jangka pendek belum cukup kuat. Tunggu konfirmasi pergerakan DXY atau tembusnya MA50."
        else:
            action = "WASPADA / AMANKAN PROFIT"
            card_cls = "decision-warn"
            advice = "Risiko koreksi lebih besar. Pertimbangkan mengamankan sebagian keuntungan jika sudah profit."

    st.markdown(
        f"""
        <div class="decision-card {card_cls}">
            <div style="font-size:0.85rem;font-weight:700;text-transform:uppercase;letter-spacing:0.05em;">
                Rekomendasi Keputusan Saat Ini
            </div>
            <div style="font-size:1.65rem;font-weight:800;margin:0.25rem 0 0.4rem 0;">
                {action}
            </div>
            <div style="font-size:1rem;">{advice}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, c2, c3 = st.columns(3)
    c1.metric("Harga vs MA 50", f"${latest_gold:,.2f}", f"{((latest_gold/ma50_now)-1)*100:+.2f}% dari MA50")
    c2.metric("Perubahan DXY (5 Hari)", f"{dxy_5d_pct:+.2f}%")
    c3.metric("Indeks Volatilitas (VIX)", f"{vix_now:.2f}")

    st.markdown("**Alasan di balik rekomendasi ini:**")
    for r in reasons:
        st.markdown(f"- {r}")

    st.caption(
        "Disclaimer: Dashboard ini dibuat untuk tujuan edukasi proyek Lab Data Sains dan bukan merupakan nasihat keuangan profesional."
    )
