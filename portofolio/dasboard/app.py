import streamlit as st
import tensorflow as tf
import pickle
import numpy as np
import re, string
import matplotlib.pyplot as plt
import pandas as pd
from collections import Counter
from Sastrawi.Stemmer.StemmerFactory import StemmerFactory

# =========================
# PAGE CONFIG
# =========================
st.set_page_config(
    page_title="Analisis Sentimen LSTM (TF-IDF)",
    page_icon="💬",
    layout="wide"
)

# =========================
# CSS (tetap seperti punyamu)
# =========================
st.markdown(
    """
    <style>
    .stApp { background: #ffffff !important; color: #111827 !important; }
    section.main > div { background: transparent !important; }

    section[data-testid="stSidebar"] {
        background: #111827 !important;
        border-right: 1px solid rgba(255,255,255,0.08) !important;
    }
    section[data-testid="stSidebar"] * { color: #E5E7EB !important; }

    .big-font { font-size: 28px !important; font-weight: 800; color: #111827 !important; margin-bottom: 4px; }
    .sub-font { font-size: 14px !important; color: #374151 !important; margin-top: 0px; }

    .card {
        background: #ffffff !important;
        border-radius: 16px;
        padding: 18px 18px 8px 18px;
        box-shadow: 0 10px 30px rgba(0,0,0,0.08);
        margin-bottom: 16px;
        border: 1px solid #E5E7EB;
    }

    .meta-box{ display:flex; flex-direction:column; gap:10px; margin-top: 8px; }
    .meta-item{ display:flex; align-items:center; gap:10px; font-size: 14px; color:#111827 !important; font-weight:600; }
    .badge-dark{
        display:inline-block; padding: 4px 10px; border-radius: 999px;
        background:#111827 !important; color:#ffffff !important;
        font-weight:700; font-size: 13px; border: 1px solid rgba(255,255,255,0.10);
    }

    textarea {
        background: #F9FAFB !important;
        color: #111827 !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 14px !important;
    }
    div[data-baseweb="textarea"] textarea {
        color: #111827 !important;
        -webkit-text-fill-color: #111827 !important;
        background: #F9FAFB !important;
        border: 1px solid #E5E7EB !important;
        border-radius: 14px !important;
    }
    div[data-baseweb="textarea"] textarea::placeholder { color: #9CA3AF !important; }
    label, .stTextArea label { color: #111827 !important; }

    div.stButton > button {
        background: #111827 !important;
        color: #ffffff !important;
        border: 1px solid #111827 !important;
        border-radius: 12px !important;
        padding: 0.65rem 1rem !important;
        font-weight: 700 !important;
    }
    div.stButton > button:hover { filter: brightness(1.1); }

    .footer { text-align:center; font-size:12px; color:#6B7280 !important; opacity:0.95; }

    /* badge tokens */
    .tok-pos{padding:3px 8px; margin:2px; border-radius:999px; border:1px solid #10B981; color:#065F46; background:#ECFDF5; font-weight:700; display:inline-block;}
    .tok-neg{padding:3px 8px; margin:2px; border-radius:999px; border:1px solid #EF4444; color:#7F1D1D; background:#FEF2F2; font-weight:700; display:inline-block;}
    .tok-neu{padding:3px 8px; margin:2px; border-radius:999px; border:1px solid #E5E7EB; color:#374151; background:#F9FAFB; font-weight:600; display:inline-block;}
    </style>
    """,
    unsafe_allow_html=True
)

# =========================
# LOAD ARTIFACTS
# =========================
@st.cache_resource
def load_artifacts():
    model = tf.keras.models.load_model("models/model.keras")

    with open("models/tfidf.pkl", "rb") as f:
        tfidf = pickle.load(f)

    with open("models/treshold.txt", "r") as f:
        threshold = float(f.read().strip())

    with open("models/stopwords.pkl", "rb") as f:
        stop_words = pickle.load(f)

    # NEW: kamus kata sentimen dari Colab
    # kalau file belum ada, tetap jalan (fitur label kata jadi netral semua)
    try:
        with open("models/term_sentiment.pkl", "rb") as f:
            term_sentiment = pickle.load(f)
    except Exception:
        term_sentiment = {}

    stemmer = StemmerFactory().create_stemmer()

    return model, tfidf, threshold, stop_words, stemmer, term_sentiment

model, tfidf, threshold, stop_words, stemmer, term_sentiment = load_artifacts()

# =========================
# PREPROCESSING (samakan Colab)
# =========================
def case_folding(text: str) -> str:
    return str(text).lower()

def cleaning(text: str) -> str:
    text = str(text)
    text = re.sub(r'@\w+|http\S+|www\S+', " ", text)         # mention & url
    text = re.sub(r'\d+', ' ', text)                         # angka
    text = re.sub(rf"[{re.escape(string.punctuation)}]", " ", text)  # tanda baca -> spasi
    text = re.sub(r'[^a-zA-Z\s]', " ", text)                 # selain huruf -> spasi
    text = re.sub(r'\s+', " ", text).strip()                 # rapikan spasi
    return text

def tokenisasi(text: str):
    return text.split()

def stopword_removal(tokens, stop_words_set: set):
    if not isinstance(tokens, list):
        return []
    return [w for w in tokens if w.lower() not in stop_words_set]

def stemming_sastrawi(tokens, stemmer_obj):
    if not isinstance(tokens, list):
        return []
    return [stemmer_obj.stem(w) for w in tokens]

def preprocess_pipeline(text: str, stop_words_set: set, stemmer_obj) -> str:
    t = case_folding(text)
    t = cleaning(t)
    tokens = tokenisasi(t)
    tokens = stopword_removal(tokens, stop_words_set)
    tokens = stemming_sastrawi(tokens, stemmer_obj)
    return " ".join(tokens)

# =========================
# WORD LABELING (revisi penguji)
# =========================
def label_tokens(tokens, term_sentiment_dict):
    labeled = []
    for w in tokens:
        lw = w.lower()
        lab = term_sentiment_dict.get(lw, "netral")  # default netral
        labeled.append((w, lab))
    return labeled

def render_labeled_tokens(labeled_tokens):
    chunks = []
    for w, lab in labeled_tokens:
        if lab == "positif":
            chunks.append(f"<span class='tok-pos'>{w} (P)</span>")
        elif lab == "negatif":
            chunks.append(f"<span class='tok-neg'>{w} (N)</span>")
        else:
            chunks.append(f"<span class='tok-neu'>{w}</span>")
    return " ".join(chunks)

# =========================
# SIDEBAR
# =========================
st.sidebar.title("⚙️ Pengaturan")
show_chart = st.sidebar.checkbox("Tampilkan grafik probabilitas", value=True)
show_debug = st.sidebar.checkbox("Tampilkan detail preprocessing", value=False)
show_top_terms = st.sidebar.checkbox("Tampilkan top fitur TF-IDF", value=False)
show_word_labels = st.sidebar.checkbox("Tampilkan label kata (positif/negatif)", value=True)

st.sidebar.markdown("---")
st.sidebar.info("Aplikasi ini menggunakan **model LSTM** yang dilatih dengan ekstraksi fitur **TF-IDF**.")
st.sidebar.markdown(f"**Threshold saat ini:** `{threshold}`")

if len(term_sentiment) == 0:
    st.sidebar.warning("term_sentiment.pkl belum ditemukan. Fitur label kata akan menampilkan semua sebagai netral.")

# =========================
# HEADER
# =========================
st.markdown("<div class='card'>", unsafe_allow_html=True)
st.markdown("<p class='big-font' style='text-align:center;'>💬 Analisis Sentimen Pantai Madura (LSTM + TF-IDF)</p>", unsafe_allow_html=True)
st.markdown(
    "<p class='sub-font' style='text-align:center;'>Masukkan teks ulasan atau upload Excel. Sistem memprediksi sentimen <b>positif</b> / <b>negatif</b> berdasarkan model dari Colab.</p>",
    unsafe_allow_html=True
)
st.markdown("</div>", unsafe_allow_html=True)

# =========================
# TABS
# =========================
tab1, tab2 = st.tabs(["📝 Input Teks", "📂 Upload Excel"])

# =========================
# TAB 1: SINGLE TEXT
# =========================
with tab1:
    col1, col2 = st.columns([3, 1])

    with col1:
        user_input = st.text_area(
            "📝 Masukkan teks:",
            placeholder="Contoh: Pantainya bagus, bersih, nyaman untuk liburan...",
            height=160
        )

    with col2:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.write("✅ **Aksi**")
        predict_btn = st.button("🔍 Prediksi Sentimen", use_container_width=True)

        st.markdown("---")
        st.markdown(
            f"""
            <div class="meta-box">
                <div class="meta-item">📦 Model: <span class="badge-dark">model.keras</span></div>
                <div class="meta-item">🧠 Fitur: <span class="badge-dark">tfidf.pkl</span></div>
                <div class="meta-item">🎚️ Threshold: <span class="badge-dark">{threshold}</span></div>
            </div>
            """,
            unsafe_allow_html=True
        )
        st.markdown("</div>", unsafe_allow_html=True)

    if predict_btn:
        if user_input.strip() == "":
            st.warning("Masukkan teks terlebih dahulu.")
        else:
            final_text = preprocess_pipeline(user_input, stop_words, stemmer)

            # TF-IDF transform + reshape LSTM
            X = tfidf.transform([final_text]).toarray()
            X_lstm = X.reshape(X.shape[0], 1, X.shape[1])

            # Prediksi: sigmoid -> prob positif
            prob_pos = float(model.predict(X_lstm, verbose=0)[0][0])
            label = "positif" if prob_pos >= threshold else "negatif"

            # OUTPUT
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            if label == "positif":
                st.success(f"🎯 Sentimen Terprediksi: **{label.upper()}**")
            else:
                st.error(f"🎯 Sentimen Terprediksi: **{label.upper()}**")

            st.write(f"**Probabilitas Positif:** `{prob_pos:.4f}`")
            st.write(f"**Probabilitas Negatif:** `{(1.0 - prob_pos):.4f}`")
            st.markdown("</div>", unsafe_allow_html=True)

            # DEBUG
            if show_debug:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.write("🔎 **Detail Preprocessing**")
                st.write("**Teks Asli:**")
                st.code(user_input)
                st.write("**Hasil Final:**")
                st.code(final_text)
                st.write("**Jumlah fitur TF-IDF:**", X.shape[1])
                st.markdown("</div>", unsafe_allow_html=True)

            # CHART
            if show_chart:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.write("📊 **Grafik Probabilitas**")
                fig, ax = plt.subplots(figsize=(3.4, 2))
                ax.bar(["Negatif", "Positif"], [1 - prob_pos, prob_pos])
                ax.set_ylim(0, 1)
                ax.set_ylabel("Probabilitas", fontsize=9)
                ax.set_title("Distribusi Probabilitas Sentimen", fontsize=10)
                ax.tick_params(axis='x', labelsize=9)
                ax.tick_params(axis='y', labelsize=8)
                plt.tight_layout()
                st.pyplot(fig)
                st.markdown("</div>", unsafe_allow_html=True)

            # LABEL KATA POS/NEG (revisi penguji)
            if show_word_labels:
                st.markdown("<div class='card'>", unsafe_allow_html=True)
                st.write("🏷️ **Tampilan Kata Berlabel (Positif/Negatif/Netral)**")

                tokens_final = final_text.split()
                labeled_tokens = label_tokens(tokens_final, term_sentiment)
                st.markdown(render_labeled_tokens(labeled_tokens), unsafe_allow_html=True)

                # tabel ringkas: kata yg kena label pos/neg + jumlah kemunculan
                df_words = pd.DataFrame(labeled_tokens, columns=["kata", "label"])
                df_words = df_words[df_words["label"].isin(["positif", "negatif"])]

                if df_words.empty:
                    st.info("Tidak ada kata yang cocok dengan kamus positif/negatif.")
                else:
                    df_counts = df_words.value_counts().reset_index(name="jumlah")
                    st.dataframe(df_counts, use_container_width=True)

                st.caption("Catatan: Label kata diambil dari kamus berbasis perbedaan rata-rata bobot TF-IDF antara kelas positif dan negatif pada data latih (term_sentiment.pkl).")
                st.markdown("</div>", unsafe_allow_html=True)

            # TOP TERMS TF-IDF
if show_top_terms:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.write("🏷️ **Top Fitur TF-IDF**")

    try:
        feature_names = tfidf.get_feature_names_out()
        scores = X[0]

        # ambil 5 fitur tertinggi
        top_idx = np.argsort(scores)[::-1][:5]
        top_items = [
            (feature_names[i], float(scores[i]))
            for i in top_idx if scores[i] > 0
        ]

        if len(top_items) == 0:
            st.info(
                "Tidak ada fitur TF-IDF yang aktif (semua skor 0). "
                "Coba teks yang lebih panjang/berbeda."
            )
        else:
            for term, val in top_items:
                # tampilkan 3 angka di belakang koma
                st.write(f"- **{term}** : {val:.3f}")

    except Exception as e:
        st.warning(f"Gagal menampilkan top fitur TF-IDF: {e}")

    st.markdown("</div>", unsafe_allow_html=True)


# =========================
# TAB 2: UPLOAD EXCEL
# =========================
with tab2:
    st.markdown("<div class='card'>", unsafe_allow_html=True)
    st.write("📂 **Upload Excel** untuk prediksi banyak ulasan sekaligus.")
    st.write("Minimal punya kolom: **Review** (opsional: pantai).")
    uploaded = st.file_uploader("Upload file .xlsx", type=["xlsx"])
    st.markdown("</div>", unsafe_allow_html=True)

    if uploaded is not None:
        df = pd.read_excel(uploaded)

        if "Review" not in df.columns:
            st.error("❌ Kolom 'Review' tidak ditemukan. Pastikan file punya kolom Review.")
            st.stop()

        # preprocessing
        df["final"] = df["Review"].astype(str).apply(lambda t: preprocess_pipeline(t, stop_words, stemmer))

        # TF-IDF + reshape LSTM
        Xb = tfidf.transform(df["final"]).toarray()
        Xb_lstm = Xb.reshape(Xb.shape[0], 1, Xb.shape[1])

        # prediksi
        prob = model.predict(Xb_lstm, verbose=0).reshape(-1)
        df["Prob_Pos"] = np.round(prob, 4)
        df["Sentimen"] = np.where(df["Prob_Pos"] >= threshold, "positif", "negatif")

        st.subheader("📄 Hasil Prediksi")
        cols_show = ["Review", "Sentimen", "Prob_Pos"]
        if "pantai" in df.columns:
            cols_show = ["pantai"] + cols_show
        st.dataframe(df[cols_show], use_container_width=True)

        st.subheader("🥧 Distribusi Sentimen")
        counts = df["Sentimen"].value_counts()
        figp, axp = plt.subplots()
        axp.pie(counts.values, labels=counts.index, autopct="%1.1f%%", startangle=90)
        axp.axis("equal")
        st.pyplot(figp)

        st.subheader("🔠 5 Kata Paling Sering Muncul")
        all_words = " ".join(df["final"]).split()
        common = Counter(all_words).most_common(5)
        if len(common) > 0:
            words, freqs = zip(*common)
            figb, axb = plt.subplots(figsize=(8, 5))
            axb.barh(list(words)[::-1], list(freqs)[::-1])
            axb.set_xlabel("Frekuensi")
            axb.set_ylabel("Kata")
            st.pyplot(figb)

        # OPTIONAL: label kata untuk baris pertama (contoh)
        if show_word_labels:
            st.subheader("🏷️ Label Kata")
            example_text = df["final"].iloc[0] if len(df) > 0 else ""
            tokens_ex = example_text.split()
            labeled_ex = label_tokens(tokens_ex, term_sentiment)
            st.markdown(render_labeled_tokens(labeled_ex), unsafe_allow_html=True)

# =========================
# FOOTER
# =========================
st.markdown("---")
st.markdown(
    "<p class='footer'>Dibuat dengan Streamlit • Model LSTM dilatih di Google Colab • Representasi fitur: TF-IDF</p>",
    unsafe_allow_html=True
)