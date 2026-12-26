import os
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st
import torch
from sklearn.pipeline import Pipeline
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.metrics.pairwise import cosine_similarity

from preprocessing import preprocess
from search_engine import NewsSearchEngine
from summarizer import get_summarizer
st.set_page_config(
    page_title="Arabic News AI",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded"
)
if "shared_article_text" not in st.session_state:
    st.session_state.shared_article_text = ""
# --------------------------- Styling ---------------------------
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cairo:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Cairo', sans-serif;
    color: #FFFFFF;
}

.stApp {
    background: #0E1117;
    color: #FFFFFF;
}

.block-container {
    padding-top: 1.5rem;
    max-width: 1250px;
}

/* Main Header */
.hero {
    background: linear-gradient(120deg,#101d3a,#243f70);
    padding: 28px 32px;
    border-radius: 18px;
    color: white;
    margin-bottom: 22px;
}

.hero h1 {
    color: white;
    font-size: 2rem;
    margin: 0;
}

.hero p {
    color: #dbe7ff;
    margin: 8px 0 0 0;
}

/* Information Cards */
.info-card {
    background: #1C2333;
    border: 1px solid #303B50;
    border-radius: 14px;
    padding: 18px;
    margin-bottom: 12px;
    color: #FFFFFF;
}

.small-muted {
    color: #B8C3D6;
    font-size: .9rem;
}

.result-title {
    color: #FFFFFF;
    font-weight: 700;
    font-size: 1.05rem;
}

/* Metrics */
div[data-testid="stMetric"] {
    background: #1C2333;
    padding: 14px;
    border-radius: 12px;
    border: 1px solid #303B50;
    color: #FFFFFF;
}

div[data-testid="stMetric"] label,
div[data-testid="stMetricValue"] {
    color: #FFFFFF;
}

/* Input Fields */
.stTextInput input,
.stTextArea textarea,
.stSelectbox div[data-baseweb="select"] {
    background-color: #1C2333;
    color: #FFFFFF;
}

/* Tabs */
.stTabs [data-baseweb="tab"] {
    color: #FFFFFF;
}

</style>
""", unsafe_allow_html=True)


DATA_CANDIDATES = [
    Path("data/processed/sanad_clean.csv"),
]
DEFAULT_DATA = next((p for p in DATA_CANDIDATES if p.exists()), None)
MODEL_DIR = Path(".models/AraBERT")

st.sidebar.title("📰 Arabic News AI")
st.sidebar.caption("Arabic News Search & Classification System")
uploaded_data = st.sidebar.file_uploader("Upload SANAD CSV (optional)", type=["csv"])
if DEFAULT_DATA:
    st.sidebar.success(f"Dataset found: {DEFAULT_DATA}")
else:
    st.sidebar.warning("No default dataset found. Upload the SANAD CSV.")

@st.cache_data(show_spinner=False)
def read_data(file_bytes, file_name, path_string):
    if file_bytes is not None:
        from io import BytesIO
        return pd.read_csv(BytesIO(file_bytes))
    return pd.read_csv(path_string)

@st.cache_data(show_spinner=False)
def prepare_frame(df):
    df = df.copy()
    if "text" not in df.columns:
        raise ValueError("The dataset must contain a 'text' column.")
    df["text"] = df["text"].fillna("").astype(str)
    if "label" not in df.columns:
        df["label"] = "Unknown"
    df["label"] = df["label"].fillna("Unknown").astype(str)
    if "text_heavy" not in df.columns:
        df["text_heavy"] = df["text"].map(lambda x: preprocess(x, "heavy"))
    else:
        df["text_heavy"] = df["text_heavy"].fillna("").astype(str)
    if "split" in df.columns:
        df["split"] = df["split"].astype(str).str.lower()
    return df

@st.cache_resource(show_spinner="Preparing classification models...")
def train_classifiers(frame):
    work = frame.copy()
    if "split" in work.columns and (work["split"] == "train").any():
        train = work[work["split"] == "train"]
    else:
        train = work
    train = train[(train["text_heavy"].str.strip() != "") & (train["label"] != "Unknown")]
    if train.empty:
        raise ValueError("No training rows found in the dataset.")
    X, y = train["text_heavy"], train["label"]
    nb = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                  max_features=300000, sublinear_tf=True)),
        ("classifier", MultinomialNB(alpha=0.1))
    ])
    lr = Pipeline([
        ("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=1,
                                  max_features=300000, sublinear_tf=True)),
        ("classifier", LogisticRegression(max_iter=1000))
    ])
    nb.fit(X, y)
    lr.fit(X, y)
    return {"Naive Bayes": nb, "Logistic Regression": lr}

@st.cache_resource(show_spinner="Building the news search index...")
def build_search_engine(frame):
    usable = frame[frame["text_heavy"].str.strip() != ""].copy()
    if usable.empty:
        raise ValueError("No preprocessed articles found for search.")
    engine = NewsSearchEngine(usable, heavy_fn=lambda x: preprocess(x, "heavy"))
    engine.add_method("tfidf")
    engine.add_method("bm25")
    return engine, usable.reset_index(drop=True)

@st.cache_resource(show_spinner="Building similar-news index...")
def build_recommendation_index(frame):
    texts = frame["text"].fillna("").astype(str).tolist()
    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=2,
                                 max_df=0.85, sublinear_tf=True,
                                 dtype=np.float32)
    matrix = vectorizer.fit_transform(texts)
    return vectorizer, matrix

@st.cache_resource
def load_arabert():
    from transformers import AutoTokenizer, AutoModelForSequenceClassification

    if not MODEL_DIR.exists():
        raise FileNotFoundError(f"AraBERT folder not found: {MODEL_DIR}")

    if not any(
        (MODEL_DIR / name).exists()
        for name in ["model.safetensors", "pytorch_model.bin"]
    ):
        raise FileNotFoundError("AraBERT model weights are missing.")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    tokenizer = AutoTokenizer.from_pretrained(str(MODEL_DIR))
    model = AutoModelForSequenceClassification.from_pretrained(str(MODEL_DIR))

    model.to(device)
    model.eval()

    return tokenizer, model, device

def arabert_predict(text):
    tokenizer, model, device = load_arabert()

    encoded = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        padding=True,
        max_length=128
    )

    encoded = {k: v.to(device) for k, v in encoded.items()}

    with torch.no_grad():
        logits = model(**encoded).logits
        probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

    id2label = model.config.id2label

    labels = [
        id2label.get(i, id2label.get(str(i), str(i)))
        for i in range(len(probs))
    ]

    return sorted(
        zip(labels, probs),
        key=lambda x: x[1],
        reverse=True
    )
@st.cache_resource(show_spinner="Loading summarization model...")
def load_summarizer():
    return get_summarizer()
st.markdown("""
<div class="hero">
  <h1>📰 Arabic News Intelligence</h1>
  <p>منصة ذكية للبحث في الأخبار العربية وتصنيفها واكتشاف الأخبار المشابهة</p>
</div>
""", unsafe_allow_html=True)

if uploaded_data is not None:
    data_bytes = uploaded_data.getvalue()
    data_name = uploaded_data.name
    try:
        raw_df = read_data(data_bytes, data_name, "")
    except Exception as e:
        st.error(f"Could not read uploaded CSV: {e}")
        st.stop()
elif DEFAULT_DATA:
    data_bytes, data_name = None, ""
    try:
        raw_df = read_data(None, "", str(DEFAULT_DATA))
    except Exception as e:
        st.error(f"Could not read dataset: {e}")
        st.stop()
else:
    st.info("To start, place `sanad_preprocessed.csv` inside `data/processed/` or upload your SANAD CSV from the sidebar.")
    st.stop()

try:
    df = prepare_frame(raw_df)
except Exception as e:
    st.error(str(e))
    st.stop()
arabert_available = (
    MODEL_DIR.exists()
    and (MODEL_DIR / "config.json").exists()
    and (
        (MODEL_DIR / "model.safetensors").exists()
        or (MODEL_DIR / "pytorch_model.bin").exists()
    )
    and (
        (MODEL_DIR / "tokenizer.json").exists()
        or (MODEL_DIR / "vocab.txt").exists()
    )
)

c1, c2, c3 = st.columns(3)
c1.metric("Total Articles", f"{len(df):,}")
c2.metric("News Categories", df["label"].nunique())
c3.metric( "Available Models", "2 Classic" + (" + AraBERT" if arabert_available else ""))
tabs = st.tabs([
    "News Classification",
    "News Search",
    "Similar News",
    "Dataset Overview",
    "News Summarization"
])
st.subheader("📰 Enter Your News Article")

article = st.text_area(
    "News text / نص الخبر",
    height=190,
    placeholder="اكتب الخبر العربي هنا...",
    key="shared_article_text"
)
# --------------------------- Classification ---------------------------
with tabs[0]:
    st.subheader("Classify an Arabic news article")
    st.write("اكتب نص الخبر وسيقوم النظام بتحديد الفئة الأقرب له.")
    
    model_options = ["Naive Bayes", "Logistic Regression"]

    if arabert_available:
        model_options.append("AraBERT")

    
    selected_model = st.selectbox(
    "Classification model",
    model_options,
    key="classification_model"
)
    if st.button("Classify News", type="primary", use_container_width=True):
        if len(article.strip()) < 10:
            st.warning("Please enter a longer news text.")
        else:
            try:
                if selected_model == "AraBERT":
                    predictions = arabert_predict(article)
                    best_label, confidence = predictions[0]
                    st.success(f"Predicted category: {best_label}")
                    st.metric("Confidence", f"{confidence:.1%}")
                    st.progress(float(confidence))
                    st.markdown("**Class probabilities**")
                    st.dataframe(pd.DataFrame(predictions, columns=["Category", "Probability"])
                                 .assign(Probability=lambda x: x["Probability"].map(lambda v: f"{v:.2%}")),
                                 use_container_width=True, hide_index=True)
                else:
                    models = train_classifiers(df)
                    model = models[selected_model]
                    processed = preprocess(article, "heavy")
                    probabilities = model.predict_proba([processed])[0]
                    classes = model.classes_
                    order = np.argsort(probabilities)[::-1]
                    best = classes[order[0]]
                    st.success(f"Predicted category: {best}")
                    st.metric("Confidence", f"{probabilities[order[0]]:.1%}")
                    st.progress(float(probabilities[order[0]]))
                    st.dataframe(pd.DataFrame({
                        "Category": classes[order],
                        "Probability": [f"{probabilities[i]:.2%}" for i in order]
                    }), use_container_width=True, hide_index=True)
            except Exception as e:
                st.error(f"Classification error: {e}")

# --------------------------- Search ---------------------------
with tabs[1]:
    st.subheader("Search Arabic news")
    query = article
    col_a, col_b = st.columns([1, 1])
    with col_a:
        method_label = st.selectbox("Search method", ["BM25", "TF-IDF"])

        method = {
            "BM25": "bm25",
            "TF-IDF": "tfidf"
        }[method_label]
    with col_b:
        top_k = st.slider("Number of results", 3, 20, 5)
    if st.button("Search", type="primary", use_container_width=True):
        if not query.strip():
            st.warning("Please enter a search query.")
        else:
            try:
                engine, search_frame = build_search_engine(df)
                method = method.lower()
                results = engine.search(query, k=top_k, method=method)
                if results.empty:
                    st.info("No matching news found. Try different keywords.")
                else:
                    st.caption(f"{len(results)} results found")
                    for _, row in results.iterrows():
                        with st.container(border=True):
                            st.markdown(f"**{int(row['rank'])}. {row.get('label', 'News')}**")
                            st.write(row["snippet"])
                            st.caption(f"Relevance score: {float(row['score']):.4f}")
            except Exception as e:
                st.error(f"Search error: {e}")

# --------------------------- Similar News ---------------------------
with tabs[2]:
    st.subheader("Find similar news")
    similar_query = article
    similar_k = st.slider("Similar articles", 3, 10, 5, key="similar_k")
    if st.button("Find Similar News", type="primary", use_container_width=True):
        if len(similar_query.strip()) < 10:
            st.warning("Please enter a longer article text.")
        else:
            try:
                vec, matrix = build_recommendation_index(df)
                q = vec.transform([similar_query])
                scores = cosine_similarity(q, matrix).ravel()
                top_idx = np.argsort(scores)[::-1][:similar_k]
                if len(top_idx) == 0 or scores[top_idx[0]] <= 0:
                    st.info("No similar articles found.")
                else:
                    for rank, idx in enumerate(top_idx, 1):
                        row = df.iloc[int(idx)]
                        with st.container(border=True):
                            st.markdown(f"**{rank}. {row['label']}** · Similarity {scores[idx]:.3f}")
                            st.write(row["text"][:500] + ("..." if len(row["text"]) > 500 else ""))
            except Exception as e:
                st.error(f"Recommendation error: {e}")

# --------------------------- Overview ---------------------------
with tabs[3]:
    st.subheader("Dataset overview")
    left, right = st.columns(2)
    with left:
        st.markdown("**Articles by category**")
        st.bar_chart(df["label"].value_counts())
    with right:
        st.markdown("**Articles by split**")
        if "split" in df.columns:
            st.bar_chart(df["split"].value_counts())
        else:
            st.info("The dataset does not contain a split column.")
    st.markdown("**Sample records**")
    display_cols = [c for c in ["label", "split", "text"] if c in df.columns]
    st.dataframe(df[display_cols].head(10), use_container_width=True, hide_index=True)

st.sidebar.divider()
st.sidebar.caption("Arabic News Search & Classification System")
st.sidebar.caption("SANAD · TF-IDF · BM25 · Naive Bayes · Logistic Regression · AraBERT")
# --------------------------- News Summarization ---------------------------
with tabs[4]:
    st.subheader("📝 News Summarization")
    st.write("Generate a short summary of your Arabic news article.")

    if st.button("Summarize News", type="primary", use_container_width=True):

        if len(article.strip()) < 30:
            st.warning("Please enter a longer news article.")

        else:
            try:
                with st.spinner("Generating summary..."):
                    st.write("Input received:")
                    st.write(article)

                    summarizer = load_summarizer()
                    summary = summarizer.summarize(article)

                st.write("Model used:", summarizer.model_name)
                st.write("Input length:", len(article))
                st.write("Raw summary:", repr(summary))

            except Exception as e:
                st.error(f"Summarization error: {e}")