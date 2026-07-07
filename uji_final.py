import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib
matplotlib.use("Agg")

from mlxtend.preprocessing import TransactionEncoder
from mlxtend.frequent_patterns import apriori, association_rules

# ==================================================
# CONFIG
# ==================================================

st.set_page_config(
    page_title="Sistem Bundling Cafe Ruang Kedua",
    page_icon="☕",
    layout="wide"
)

# ==================================================
# HEADER
# ==================================================

st.title("☕ Sistem Rekomendasi Bundling Produk")
st.subheader("Cafe Ruang Kedua")

st.markdown("""
Dashboard ini digunakan untuk menganalisis pola pembelian konsumen
menggunakan **Algoritma Apriori** dan **Association Rule** guna menghasilkan
rekomendasi strategi bundling produk.
""")

# ==================================================
# SIDEBAR
# ==================================================

st.sidebar.title("⚙️ Pengaturan")

uploaded_file = st.sidebar.file_uploader(
    "Upload Dataset Excel",
    type=["xlsx"]
)

# ==================================================
# JIKA FILE BELUM DIUPLOAD
# ==================================================

if uploaded_file is None:
    st.info("📂 Silakan upload dataset Excel terlebih dahulu melalui sidebar.")
    st.stop()

# ==================================================
# BACA DATA
# ==================================================

try:
    df_raw = pd.read_excel(uploaded_file)
except Exception as e:
    st.error(f"Gagal membaca file: {e}")
    st.stop()

# Validasi kolom wajib
REQUIRED_COLS = {"No_Transaksi", "Nama_Produk"}
if not REQUIRED_COLS.issubset(df_raw.columns):
    missing = REQUIRED_COLS - set(df_raw.columns)
    st.error(f"Kolom berikut tidak ditemukan dalam dataset: **{', '.join(missing)}**")
    st.stop()

# ==================================================
# DASHBOARD INFO
# ==================================================

st.subheader("📋 Informasi Dataset")

col1, col2, col3 = st.columns(3)

with col1:
    st.metric("Jumlah Baris", f"{len(df_raw):,}")

with col2:
    st.metric("Jumlah Transaksi", f"{df_raw['No_Transaksi'].nunique():,}")

with col3:
    st.metric("Jumlah Produk", f"{df_raw['Nama_Produk'].nunique():,}")

with st.expander("🔍 Lihat Preview Data (5 baris pertama)"):
    st.dataframe(df_raw.head(), use_container_width=True)

# ==================================================
# PARAMETER
# ==================================================

st.subheader("⚙️ Parameter Apriori")

c1, c2, c3 = st.columns(3)

with c1:
    support_percent = st.slider(
        "Minimum Support (%)",
        min_value=1, max_value=100, value=5, step=1,
        help="Seberapa sering kombinasi produk muncul dalam semua transaksi."
    )

with c2:
    confidence_percent = st.slider(
        "Minimum Confidence (%)",
        min_value=1, max_value=100, value=30, step=1,
        help="Seberapa sering rule terbukti benar."
    )

with c3:
    min_lift = st.number_input(
        "Minimum Lift",
        min_value=1.00, value=1.00, step=0.10, format="%.2f",
        help="Lift > 1 berarti kombinasi produk lebih sering terjadi dari kebetulan."
    )

min_support    = support_percent / 100
min_confidence = confidence_percent / 100

# ==================================================
# INISIALISASI SESSION STATE
# ==================================================

if "hasil_analisis" not in st.session_state:
    st.session_state.hasil_analisis = None

# ==================================================
# TOMBOL ANALISIS
# ==================================================

if st.button("🔍 Analisis Data", type="primary", use_container_width=True):

    with st.spinner("Sedang menganalisis data..."):

        # ------------------------------------------
        # CLEANING
        # ------------------------------------------

        df = df_raw.dropna(subset=["No_Transaksi", "Nama_Produk"]).drop_duplicates()

        if df.empty:
            st.error("Dataset kosong setelah proses pembersihan data.")
            st.stop()

        # ------------------------------------------
        # TOP PRODUK TERLARIS
        # ------------------------------------------

        produk_terlaris = (
            df["Nama_Produk"]
            .value_counts()
            .head(10)
            .sort_values()
        )

        # ------------------------------------------
        # GROUP TRANSAKSI
        # ------------------------------------------

        transactions = (
            df.groupby("No_Transaksi")["Nama_Produk"]
            .apply(list)
            .tolist()
        )

        if len(transactions) == 0:
            st.error("Tidak ada transaksi valid yang dapat diproses.")
            st.stop()

        # ------------------------------------------
        # TRANSFORMASI
        # ------------------------------------------

        te = TransactionEncoder()
        te_array = te.fit(transactions).transform(transactions)
        basket = pd.DataFrame(te_array, columns=te.columns_)

        # ------------------------------------------
        # FREQUENT ITEMSET
        # ------------------------------------------

        frequent_itemsets = apriori(
            basket,
            min_support=min_support,
            use_colnames=True
        )

        if frequent_itemsets.empty:
            st.error(
                f"Tidak ada Frequent Itemset ditemukan dengan Support ≥ {support_percent}%. "
                "Coba turunkan nilai Minimum Support."
            )
            st.stop()

        frequent_display = frequent_itemsets.copy()
        frequent_display["itemsets"] = (
            frequent_display["itemsets"]
            .apply(lambda x: ", ".join(sorted(list(x))))
        )
        frequent_display["support"] = frequent_display["support"].round(4)

        # ------------------------------------------
        # ASSOCIATION RULE
        # ------------------------------------------

        rules = association_rules(
            frequent_itemsets,
            metric="confidence",
            min_threshold=min_confidence
        )

        rules = rules[rules["lift"] >= min_lift]

        if rules.empty:
            st.warning(
                f"Tidak ditemukan Association Rule dengan parameter saat ini.\n\n"
                f"- Support: {support_percent}% | Confidence: {confidence_percent}% | Lift: {min_lift}\n\n"
                "Saran: coba turunkan nilai Support ke 5%, Confidence ke 30%, Lift ke 1.0."
            )
            st.stop()

        # Format tampilan
        rules_display = rules.copy()
        rules_display["antecedents"] = (
            rules_display["antecedents"].apply(lambda x: ", ".join(sorted(list(x))))
        )
        rules_display["consequents"] = (
            rules_display["consequents"].apply(lambda x: ", ".join(sorted(list(x))))
        )
        rules_display["support"]    = rules_display["support"].round(4)
        rules_display["confidence"] = rules_display["confidence"].round(4)
        rules_display["lift"]       = rules_display["lift"].round(4)

        # Hapus duplikat pasangan terbalik — simpan hanya yang lift-nya lebih tinggi
        rules_display["_pair"] = rules_display.apply(
            lambda r: tuple(sorted([r["antecedents"], r["consequents"]])), axis=1
        )
        rules_display = (
            rules_display
            .sort_values(by="lift", ascending=False)
            .drop_duplicates(subset="_pair")
            .drop(columns=["_pair"])
            .reset_index(drop=True)
        )

        # ------------------------------------------
        # SIMPAN KE SESSION STATE
        # ------------------------------------------

        st.session_state.hasil_analisis = {
            "produk_terlaris": produk_terlaris,
            "frequent_display": frequent_display,
            "rules_display": rules_display,
        }

# ==================================================
# TAMPILKAN HASIL (dari session_state)
# ==================================================

if st.session_state.hasil_analisis is not None:

    hasil          = st.session_state.hasil_analisis
    produk_terlaris  = hasil["produk_terlaris"]
    frequent_display = hasil["frequent_display"]
    rules_display    = hasil["rules_display"]

    # ==========================================
    # TOP PRODUK TERLARIS
    # ==========================================

    st.subheader("🏆 Top 10 Produk Terlaris")

    fig_top, ax_top = plt.subplots(figsize=(10, 5))
    bars_top = ax_top.barh(produk_terlaris.index, produk_terlaris.values, color="#4C72B0")
    ax_top.bar_label(bars_top, padding=3)
    ax_top.set_title("Top 10 Produk Terlaris", fontsize=14, fontweight="bold")
    ax_top.set_xlabel("Jumlah Terjual")
    ax_top.set_ylabel("Produk")
    plt.tight_layout()
    st.pyplot(fig_top)
    plt.close(fig_top)

    # ==========================================
    # FREQUENT ITEMSET
    # ==========================================

    st.subheader("📦 Frequent Itemset")
    st.dataframe(
        frequent_display.sort_values(by="support", ascending=False),
        use_container_width=True
    )

    # ==========================================
    # TABEL ASSOCIATION RULE + PENCARIAN
    # ==========================================

    st.subheader("🔗 Association Rule")

    st.dataframe(
        rules_display[["antecedents", "consequents", "support", "confidence", "lift"]],
        use_container_width=True
    )

    # ==========================================
    # STATISTIK RULE
    # ==========================================

    st.subheader("📊 Statistik Rule")

    s1, s2, s3, s4 = st.columns(4)
    with s1:
        st.metric("Jumlah Rule",            len(rules_display))
    with s2:
        st.metric("Lift Tertinggi",         round(rules_display["lift"].max(), 4))
    with s3:
        st.metric("Confidence Rata-rata",   round(rules_display["confidence"].mean(), 4))
    with s4:
        st.metric("Support Rata-rata",      round(rules_display["support"].mean(), 4))

    # ==========================================
    # TOP 10 BUNDLING
    # ==========================================

    st.subheader("🎯 Top  Rekomendasi Bundling")

    for jumlah, (_, row) in enumerate(rules_display.head(10).iterrows(), start=1):
        st.success(
            f"**#{jumlah} — {row['antecedents']}  ➜  {row['consequents']}**\n\n"
            f"Support: `{row['support']}`  |  "
            f"Confidence: `{row['confidence']}`  |  "
            f"Lift: `{row['lift']}`"
        )

    # ==========================================
    # GRAFIK FREQUENT ITEMSET
    # ==========================================

    st.subheader("📈 Top 10 Frequent Itemset")

    top_itemset = (
        frequent_display
        .sort_values(by="support", ascending=False)
        .head(10)
        .sort_values(by="support")
    )

    fig1, ax1 = plt.subplots(figsize=(10, 5))
    bars1 = ax1.barh(top_itemset["itemsets"], top_itemset["support"], color="#55A868")
    ax1.bar_label(bars1, fmt="%.4f", padding=3)
    ax1.set_title("Top 10 Frequent Itemset berdasarkan Support", fontsize=13, fontweight="bold")
    ax1.set_xlabel("Support")
    ax1.set_ylabel("Itemset")
    plt.tight_layout()
    st.pyplot(fig1)
    plt.close(fig1)

    # ==========================================
    # GRAFIK CONFIDENCE
    # ==========================================

    st.subheader("📊 Top 10 Rule berdasarkan Confidence")

    confidence_chart = (
        rules_display
        .sort_values(by="confidence", ascending=False)
        .head(10)
        .sort_values(by="confidence")
    )
    labels_conf = confidence_chart["antecedents"] + "  ➜  " + confidence_chart["consequents"]

    fig2, ax2 = plt.subplots(figsize=(10, 5))
    bars2 = ax2.barh(labels_conf, confidence_chart["confidence"], color="#C44E52")
    ax2.bar_label(bars2, fmt="%.4f", padding=3)
    ax2.set_title("Top 10 Rule berdasarkan Confidence", fontsize=13, fontweight="bold")
    ax2.set_xlabel("Confidence")
    ax2.set_ylabel("Rule")
    plt.tight_layout()
    st.pyplot(fig2)
    plt.close(fig2)

    # ==========================================
    # GRAFIK LIFT
    # ==========================================

    st.subheader("📈 Top 10 Rule berdasarkan Lift")

    lift_chart = (
        rules_display
        .sort_values(by="lift", ascending=False)
        .head(10)
        .sort_values(by="lift")
    )
    labels_lift = lift_chart["antecedents"] + "  ➜  " + lift_chart["consequents"]

    fig3, ax3 = plt.subplots(figsize=(10, 5))
    bars3 = ax3.barh(labels_lift, lift_chart["lift"], color="#8172B2")
    ax3.bar_label(bars3, fmt="%.4f", padding=3)
    ax3.set_title("Top 10 Rule berdasarkan Lift Ratio", fontsize=13, fontweight="bold")
    ax3.set_xlabel("Lift")
    ax3.set_ylabel("Rule")
    plt.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    # ==========================================
    # KESIMPULAN
    # ==========================================

    st.subheader("📝 Kesimpulan")

    best_rule = rules_display.iloc[0]

    st.info(
        f"Bundling terbaik adalah **{best_rule['antecedents']}** dengan "
        f"**{best_rule['consequents']}**, memiliki nilai lift sebesar "
        f"**{best_rule['lift']}** dan confidence **{best_rule['confidence']}**."
    )

    # ==========================================
    # DOWNLOAD
    # ==========================================

    st.subheader("📥 Download Hasil")

    dl1, dl2 = st.columns(2)

    with dl1:
        csv_rules = rules_display[
            ["antecedents", "consequents", "support", "confidence", "lift"]
        ].to_csv(index=False)

        st.download_button(
            label="⬇️ Download Association Rule (CSV)",
            data=csv_rules,
            file_name="hasil_association_rule.csv",
            mime="text/csv",
            use_container_width=True
        )

    with dl2:
        csv_itemset = frequent_display.to_csv(index=False)

        st.download_button(
            label="⬇️ Download Frequent Itemset (CSV)",
            data=csv_itemset,
            file_name="hasil_frequent_itemset.csv",
            mime="text/csv",
            use_container_width=True
        )
