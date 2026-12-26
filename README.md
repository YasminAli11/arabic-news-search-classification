<div align="center">

# 📰 Arabic News Intelligence

**Search, classify, summarize and explore Arabic news in one app**

منصة ذكية للبحث في الأخبار العربية وتصنيفها وتلخيصها واكتشاف الأخبار المشابهة

[Overview](#-overview) • [Features](#-features) • [Results](#-results) • [Getting started](#-getting-started) • [Team](#-team)

</div>

---

## 🔎 Overview

Arabic news is produced in large volumes, and its rich morphology and spelling variation make it harder to process. This project builds a complete pipeline, from raw articles to an interactive web app, and compares classical methods with transformer models.

```mermaid
flowchart LR
    A[SANAD & XL-Sum] --> B[Cleaning & EDA]
    B --> C[Arabic preprocessing]
    C --> D[Search]
    C --> E[Classification]
    B --> F[Summarization]
    B --> G[Recommendation]
    D & E & F & G --> H[Streamlit app]
```

## ✨ Features

| App tab | What you get | Methods |
|---|---|---|
| **News Classification** | Category and confidence for an article | Naive Bayes, Logistic Regression, AraBERT |
| **News Search** | Ranked results with relevance scores | BM25, TF-IDF |
| **Similar News** | The closest articles to yours | TF-IDF + cosine similarity |
| **Dataset Overview** | Category and split charts, sample records | |
| **News Summarization** | A short summary of an article | mT5 XLSum by default |

## 📚 Data

| Dataset | Used for | Size after cleaning |
|---|---|---|
| [SANAD](https://huggingface.co/datasets/Mouwiya/SANAD) | Search, classification, recommendation | 45,433 articles, 7 balanced classes |
| [XL-Sum (Arabic)](https://huggingface.co/datasets/csebuetnlp/xlsum) | Summarization | 37,315 train / 4,684 validation / 4,688 test |

**Categories:** Culture, Finance, Medical, Politics, Religion, Sports, Tech

**SANAD split:** 80 / 10 / 10, stratified (36,346 / 4,543 / 4,544)

## ⚙️ Preprocessing

- **Light** (transformers and summarization): Unicode normalization, removal of links, diacritics, tatweel and invisible characters.
- **Heavy** (TF-IDF, BM25, classical models): light cleaning, then punctuation removal, stop-word removal (negations are kept) and letter normalization.

Stemming shrank the vocabulary from about 193K to 33K words but slightly lowered accuracy, so it is off by default.

## 📊 Results

### Classification (test set, 4,544 articles)

| Model | Accuracy | Macro F1 |
|---|:---:|:---:|
| Naive Bayes | 96.17% | 96.16% |
| Logistic Regression | 97.54% | 97.53% |
| **AraBERT (fine-tuned)** | **98.68%** | **98.68%** |

The scores come from the notebook. The app retrains the two classical models at startup with its own settings, so they may differ slightly.

### Search (500 queries)

| Model | P@10 | NDCG@10 | Recall@10* | MRR* |
|---|:---:|:---:|:---:|:---:|
| TF-IDF | 0.757 | 0.763 | 0.276 | 0.156 |
| **BM25** | **0.828** | **0.836** | **0.294** | **0.171** |

P@10 and NDCG@10 count a result as relevant if it shares the query's category. *Known-item search: only the article the query was taken from is relevant.

### Recommendation (200 articles)

| Method | Precision@5 (same category) |
|---|:---:|
| **TF-IDF + cosine** | **0.932** |
| Multilingual sentence embeddings | 0.911 |

### Summarization (XL-Sum test sample, 500 articles)

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L |
|---|:---:|:---:|:---:|
| Lead-1 (baseline) | 14.29 | 3.19 | 11.27 |
| **mT5 XLSum** | **28.77** | **13.06** | **25.02** |

## 🚀 Getting started

### 1. Train and generate the files (Kaggle)

Import the notebook, set **Accelerator** to GPU T4 x2, turn **Internet** on, then choose **Save Version → Save & Run All**.

### 2. Place the files

Download these from the notebook's **Output** tab:

| From Kaggle | Put it in |
|---|---|
| `data/processed/sanad_clean.csv` | `streamlit_app/data/processed/` |
| contents of `arabert_full_finetuned/` | `streamlit_app/.models/AraBERT/` |

AraBERT is optional: without it, the app offers the two classical models.

### 3. Run the app

Download the repository using **Code → Download ZIP** on GitHub, extract it, and open a terminal in the extracted repository root.

```bash
cd streamlit_app
pip install -r requirements.txt
streamlit run app.py
```

The first run is slower because the app preprocesses the articles, builds its indexes and downloads the summarization model.

### 4. Configure secrets (if required)

If the application uses Streamlit secrets, configure the required keys locally in `streamlit_app/.streamlit/secrets.toml`, using the key names expected by the application.

For Streamlit Community Cloud, enter them in the app's Secrets settings instead.

Never commit passwords, tokens, or API keys.

## 🗂️ Project structure

```text
arabic-news-search-classification/
├── README.md
├── Arabic_News_Search.ipynb
└── streamlit_app/
    ├── app.py
    ├── preprocessing.py
    ├── search_engine.py
    ├── summarizer.py
    ├── requirements.txt
    ├── news.txt
    ├── data/
    │   └── processed/
    ├── .models/
    │   └── AraBERT/
    └── .streamlit/
```

- `Arabic_News_Search.ipynb`: Complete NLP pipeline, experiments and evaluation results.
- `app.py`: Streamlit user interface and system integration.
- `preprocessing.py`: Arabic text cleaning and normalization.
- `search_engine.py`: TF-IDF and BM25 search methods.
- `summarizer.py`: News summarization models.
- `requirements.txt`: Required Python dependencies.
- `news.txt`: News text file.
- `data/`: Dataset and processed data files.
- `.models/`: Optional generated model weights.
- `.streamlit/`: Local Streamlit configuration, if needed.

Generated data and model weights can be prepared using the notebook. Local secrets and Python cache files should not be committed.

## 👩‍💻 Team

| Member | Role |
|---|---|
| **Mai Osama** | Data collection, cleaning and EDA |
| **Shahd Mohamed Elsayed** | Arabic preprocessing |
| **Yasmin Ali Abdelghani** | Search and retrieval |
| **Hadeer Ayman Khalil** | Classification |
| **Hafsa Ibrahim Mohamed** | Summarization |
| **Salma Wael Salem** | Similar news recommendation |
| **Manar** | Streamlit interface |
