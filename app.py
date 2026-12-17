from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error
import streamlit as st

st.set_page_config(
    page_title="Dashboard Keputusan Harga Emas (2016-2026)",
    page_icon="🪙",
    layout="wide",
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

    # Batasi outlier ekstrem perubahan harian (mis. Minyak WTI April 2020) khusus untuk stabilitas fitur ML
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

    # Fitur lag dari data hari ini (t) dan sebelumnya untuk memprediksi perubahan emas besok (t+1)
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

    # Time-series split 80% train (data lama), 20% test (data terbaru) - tidak diacak!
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

    # Baris paling akhir (hari terakhir di dataset) untuk memprediksi t+1
    latest_row = df.dropna(subset=feature_cols).iloc[-1]
    latest_features = latest_row[feature_cols].to_frame().T
    next_pred_pct = float(model.predict(latest_features)[0])
    next_pred_price = float(latest_row["Emas"] * (1 + next_pred_pct / 100.0))

    return {
        "model": model,
        "feature_cols": feature_cols,
        "test_df": test_df,
        "mae_price": mae_price,
        "rmse_price": rmse_price,
        "dir_acc": dir_acc,
        "latest_row": latest_row,
        "next_pred_pct": next_pred_pct,
        "next_pred_price": next_pred_price,
    }


prices, changes, corr = load_data()
ml_res = train_predictive_model(prices, changes)

# ===================== SIDEBAR =====================
st.sidebar.title("Pengaturan Dashboard")
st.sidebar.markdown("Sesuaikan rentang waktu dan profil pengambil keputusan:")

min_date = prices["Date"].min().date()
max_date = prices["Date"].max().date()
date_range = st.sidebar.date_input(
    "Rentang Tanggal Analisis",
    value=(min_date, max_date),
    min_value=min_date,
    max_value=max_date,
)

if isinstance(date_range, tuple) and len(date_range) == 2:
    start_d, end_d = pd.to_datetime(date_range[0]), pd.to_datetime(date_range[1])
else:
    start_d, end_d = pd.to_datetime(min_date), pd.to_datetime(max_date)

user_profile = st.sidebar.radio(
    "Profil Pengambil Keputusan",
    [
        "Investor Jangka Panjang (Nabung Emas)",
        "Trader / Investor Jangka Pendek",
    ],
)

ma_window = st.sidebar.selectbox(
    "Garis Tren Rata-rata (Moving Average)",
    options=[20, 50, 200],
    index=1,
    format_func=lambda x: f"MA {x} Hari",
)

st.sidebar.divider()
st.sidebar.caption(
    "Sumber data: Yahoo Finance (2016–2026) | 2.752 hari transaksi bersih tanpa missing value."
)

# Filter data sesuai tanggal
p_filt = prices[(prices["Date"] >= start_d) & (prices["Date"] <= end_d)].copy()
c_filt = changes[(changes["Date"] >= start_d) & (changes["Date"] <= end_d)].copy()

if p_filt.empty:
    st.warning("Tidak ada data pada rentang tanggal tersebut. Silakan perluas rentang tanggal.")
    st.stop()

p_filt["MA"] = p_filt["Emas"].rolling(ma_window).mean()

# ===================== HEADER =====================
st.title("Dashboard Analisis & Pengambilan Keputusan Harga Emas")
st.markdown(
    "Dashboard ini dirancang untuk membantu individu maupun tim pengelola aset memahami kondisi pasar emas "
    "secara menyeluruh melalui 4 pilar: **Deskriptif, Diagnostik, Prediktif, dan Preskriptif**."
)

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "1. Deskriptif (Apa yang Terjadi?)",
        "2. Diagnostik (Mengapa Terjadi?)",
        "3. Prediktif (Apa yang Akan Terjadi?)",
        "4. Preskriptif (Apa yang Sebaiknya Dilakukan?)",
    ]
)

# ===================== TAB 1: DESKRIPTIF =====================
with tab1:
    st.subheader("1. Analisis Deskriptif: Gambaran Pergerakan Harga Emas")
    st.write(
        "Bagian ini merangkum apa yang sudah terjadi pada harga emas selama periode yang kamu pilih."
    )

    last_price = p_filt["Emas"].iloc[-1]
    first_price = p_filt["Emas"].iloc[0]
    total_return = ((last_price - first_price) / first_price) * 100
    last_daily_pct = c_filt["Perubahan Emas (%)"].iloc[-1] if not c_filt.empty else 0.0
    high_price = p_filt["Emas"].max()
    low_price = p_filt["Emas"].min()

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Harga Emas Terakhir", f"${last_price:,.2f}", f"{last_daily_pct:+.2f}% (harian)")
    k2.metric("Perubahan Total Periode", f"{total_return:+.2f}%", f"Dari ${first_price:,.2f}")
    k3.metric("Harga Tertinggi", f"${high_price:,.2f}")
    k4.metric("Harga Terendah", f"${low_price:,.2f}")

    fig_desc = go.Figure()
    fig_desc.add_trace(
        go.Scatter(
            x=p_filt["Date"],
            y=p_filt["Emas"],
            mode="lines",
            name="Harga Emas (USD/oz)",
            line=dict(color="#D97706", width=2),
        )
    )
    fig_desc.add_trace(
        go.Scatter(
            x=p_filt["Date"],
            y=p_filt["MA"],
            mode="lines",
            name=f"Rata-rata {ma_window} Hari (MA{ma_window})",
            line=dict(color="#1D4ED8", width=1.8, dash="dash"),
        )
    )
    fig_desc.update_layout(
        title="Tren Harga Emas & Garis Rata-Rata Bergerak",
        xaxis_title="Tanggal",
        yaxis_title="Harga (USD / Troy Ounce)",
        hovermode="x unified",
        height=430,
    )
    st.plotly_chart(fig_desc, use_container_width=True)

    with st.expander("Lihat Ringkasan Statistik Tabel (Data Terpilih)"):
        summary = p_filt.drop(columns=["Date", "MA"]).describe().T[["min", "mean", "50%", "max", "std"]]
        summary.columns = ["Minimum", "Rata-rata", "Median", "Maksimum", "Std Deviasi"]
        st.dataframe(summary.round(2), use_container_width=True)

# ===================== TAB 2: DIAGNOSTIK =====================
with tab2:
    st.subheader("2. Analisis Diagnostik: Faktor Penggerak Harga Emas")
    st.write(
        "Bagian ini menjelaskan **mengapa** harga emas naik atau turun dengan melihat hubungannya terhadap 5 faktor ekonomi global. "
        "*Catatan: korelasi menunjukkan keterkaitan arah gerak, bukan sebab-akibat mutlak.*"
    )

    col_left, col_right = st.columns([1.1, 1.4])
    with col_left:
        corr_sorted = corr.sort_values("Korelasi dengan perubahan emas")
        colors = ["#B45309" if v < 0 else "#2563EB" for v in corr_sorted["Korelasi dengan perubahan emas"]]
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
            title="Korelasi Perubahan Harian dengan Emas",
            xaxis_title="Koefisien Korelasi Pearson (-1 s/d +1)",
            xaxis=dict(range=[-0.6, 0.35]),
            height=360,
        )
        st.plotly_chart(fig_corr, use_container_width=True)

        st.info(
            "**Cara baca mudahnya:**\n"
            "- **DXY (-0,387)** dan **Yield Treasury AS 10 tahun (-0,273)** punya hubungan berlawanan paling kuat. "
            "Artinya, saat Dolar AS atau imbal hasil obligasi AS naik, harga emas cenderung tertekan turun.\n"
            "- **S&P 500, VIX, dan Minyak WTI** punya korelasi harian yang sangat lemah (mendekati 0)."
        )

    with col_right:
        selected_factor = st.selectbox(
            "Pilih Faktor untuk Dibandingkan Langsung dengan Emas:",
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
                line=dict(color="#D97706", width=2),
            ),
            secondary_y=False,
        )
        fig_dual.add_trace(
            go.Scatter(
                x=p_filt["Date"],
                y=p_filt[selected_factor],
                name=selected_factor,
                line=dict(color="#2563EB", width=1.6),
            ),
            secondary_y=True,
        )
        fig_dual.update_layout(
            title=f"Perbandingan Emas vs {selected_factor}",
            hovermode="x unified",
            height=360,
        )
        fig_dual.update_yaxes(title_text="Harga Emas (USD)", secondary_y=False)
        fig_dual.update_yaxes(title_text=selected_factor, secondary_y=True)
        st.plotly_chart(fig_dual, use_container_width=True)

        st.caption(
            "Catatan kualitas data: Minyak WTI memiliki nilai historis ekstrem pada April 2020 (-37,63 / -305,97% harian) akibat krisis awal pandemi COVID-19."
        )

# ===================== TAB 3: PREDIKTIF =====================
with tab3:
    st.subheader("3. Analisis Prediktif: Proyeksi Harga & Simulasi Skenario")
    st.write(
        "Model **Random Forest Regressor** dilatih menggunakan 80% data historis awal dan diuji pada 20% data terbaru "
        "(tanpa mengacak tanggal, serta hanya memakai data hari ini/sebelumnya untuk memprediksi hari berikutnya)."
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
            line=dict(color="#111827", width=2),
        )
    )
    fig_pred.add_trace(
        go.Scatter(
            x=test_df["Date"],
            y=test_df["pred_price"],
            mode="lines",
            name="Prediksi Model",
            line=dict(color="#D97706", width=1.8, dash="dot"),
        )
    )
    fig_pred.update_layout(
        title="Evaluasi Model pada 20% Data Terbaru (Aktual vs Prediksi)",
        xaxis_title="Tanggal",
        yaxis_title="Harga Emas (USD)",
        hovermode="x unified",
        height=390,
    )
    st.plotly_chart(fig_pred, use_container_width=True)

    st.markdown("#### Simulasi 'Bagaimana Jika' (*What-If Analysis*)")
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
        f"**Hasil Simulasi:** Dengan skenario tersebut, model memperkirakan emas besok berada di kisaran "
        f"**${sim_price:,.2f}** ({sim_pct:+.2f}% dari harga terakhir ${ml_res['latest_row']['Emas']:,.2f})."
    )

# ===================== TAB 4: PRESKRIPTIF =====================
with tab4:
    st.subheader("4. Analisis Preskriptif: Rekomendasi Keputusan")
    st.write(
        f"Rekomendasi di bawah ini disesuaikan otomatis untuk profil: **{user_profile}**."
    )

    latest_gold = float(prices["Emas"].iloc[-1])
    ma50_now = float(prices["Emas"].rolling(50).mean().iloc[-1])
    ma200_now = float(prices["Emas"].rolling(200).mean().iloc[-1])
    dxy_5d_pct = float(((prices["DXY (indeks dolar AS)"].iloc[-1] / prices["DXY (indeks dolar AS)"].iloc[-6]) - 1) * 100)
    vix_now = float(prices["VIX (indeks volatilitas)"].iloc[-1])
    pred_pct_now = ml_res["next_pred_pct"]

    # Hitung skor sinyal sederhana & transparan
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
            box_fn = st.success
            advice = "Cocok untuk menambah porsi tabungan emas secara bertahap (Dollar-Cost Averaging)."
        elif score >= 0:
            action = "TAHAN / BELI BERTAHAP KECIL"
            box_fn = st.info
            advice = "Pertahankan aset yang ada. Jika ingin beli, pecah dana menjadi beberapa kali pembelian agar aman."
        else:
            action = "TAHAN & TUNGGU HARGA DISKON"
            box_fn = st.warning
            advice = "Sinyal jangka pendek sedang tertekan. Tahan dulu pembelian besar sampai tekanan Dolar mereda."
    else:
        if score >= 2:
            action = "PELUANG BELI JANGKA PENDEK"
            box_fn = st.success
            advice = "Momentum tren dan faktor makro sedang mendukung. Tetap pasang batas risiko (stop-loss)."
        elif score >= 0:
            action = "WAIT & SEE (TAHAN POSISI)"
            box_fn = st.info
            advice = "Arah jangka pendek belum cukup kuat. Tunggu konfirmasi pergerakan DXY atau tembusnya MA50."
        else:
            action = "WASPADA / AMANKAN PROFIT"
            box_fn = st.warning
            advice = "Risiko koreksi lebih besar. Pertimbangkan mengamankan sebagian keuntungan jika sudah profit."

    box_fn(f"### Rekomendasi Saat Ini: {action}\n{advice}")

    st.markdown("**Alasan di balik rekomendasi ini:**")
    for r in reasons:
        st.markdown(f"- {r}")

    c1, c2, c3 = st.columns(3)
    c1.metric("Harga vs MA 50", f"${latest_gold:,.2f}", f"{((latest_gold/ma50_now)-1)*100:+.2f}% dari MA50")
    c2.metric("Perubahan DXY (5 Hari)", f"{dxy_5d_pct:+.2f}%")
    c3.metric("Indeks Volatilitas (VIX)", f"{vix_now:.2f}")

    st.caption(
        "Disclaimer: Dashboard ini dibuat untuk tujuan edukasi proyek Lab Data Sains dan bukan merupakan nasihat keuangan profesional."
    )
