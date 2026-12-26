"""
Part 3 - News Search & Retrieval  (Arabic News Search & Classification System)

What this module does
---------------------
Given a user query (Arabic text) it returns the k most relevant news articles,
best first.  Two scoring models are available, all with the same interface:

    tfidf     tf x idf weights + cosine similarity   (lecture: tf-idf + vector space model)
    bm25      improved tf-idf (saturation + length)

Preprocessing
-------------
Documents are indexed on the preprocessed column (text_heavy).
Queries are cleaned with  preprocessing.preprocess(text, mode="heavy").
RULE: documents and queries MUST go through the SAME preprocessing.
Documents are preprocessed ONCE (before building the engine);
the query is preprocessed on every search call.

Typical use (this is what member 7 / Streamlit needs):

    from search_engine import NewsSearchEngine
    engine = NewsSearchEngine(df)               # df has text_heavy, text, label
    engine.add_method("bm25")
    results = engine.search("علاج مرض السكري", k=10, method="bm25")
"""
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.metrics.pairwise import linear_kernel


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------
def split_tokens(text):
    """Documents are already preprocessed (tokens separated by spaces),
    so the 'analyzer' of every vectorizer just splits on whitespace.
    """
    return text.split()


def top_k(scores, k):
    """Indices and scores of the k highest scores, best first.

    argpartition finds the top k without sorting all documents (fast for 45k docs),
    then we sort only those k."""
    k = min(k, len(scores))
    idx = np.argpartition(-scores, k - 1)[:k]
    idx = idx[np.argsort(-scores[idx])]
    return idx, scores[idx]


# --------------------------------------------------------------------------
# Searchers: every searcher implements  fit(docs)  and  scores(query)
# --------------------------------------------------------------------------
class BaseSearcher:
    name = "base"
    drop_zero = True            # word-based models: score 0 = no common word = not a result

    def __init__(self, preprocess_query):
        self.preprocess_query = preprocess_query   # function: raw query -> processed query

    def fit(self, docs):
        raise NotImplementedError

    def scores(self, query):
        """One score per document (numpy array)."""
        raise NotImplementedError

    def search(self, query, k=10):
        s = self.scores(query)
        idx, sc = top_k(s, k)
        if self.drop_zero:
            keep = sc > 0
            idx, sc = idx[keep], sc[keep]
        return idx, sc


class TfidfSearcher(BaseSearcher):
    """Vector space model: tf-idf weights + cosine similarity.

    sublinear_tf=True -> tf weight = 1 + log(tf)  (same idea as the lecture's 1 + log10 tf).
    TfidfVectorizer L2-normalizes every vector, so  dot product == cosine similarity.
    """
    name = "tfidf"

    def __init__(self, preprocess_query, sublinear_tf=True, min_df=1, max_df=1.0):
        super().__init__(preprocess_query)
        self.vec = TfidfVectorizer(analyzer=split_tokens, sublinear_tf=sublinear_tf,
                                   min_df=min_df, max_df=max_df)

    def fit(self, docs):
        self.matrix = self.vec.fit_transform(docs)       # docs x words, sparse
        self.terms = self.vec.get_feature_names_out()
        return self

    def scores(self, query):
        q_vec = self.vec.transform([self.preprocess_query(query)])
        return linear_kernel(q_vec, self.matrix).ravel()  # cosine(query, every doc)

    def explain(self, query, doc_id):
        """How much each query word adds to the score of ONE document (term by term)."""
        q_vec = self.vec.transform([self.preprocess_query(query)])
        parts = q_vec.multiply(self.matrix[doc_id]).tocoo()
        out = pd.DataFrame({"term": self.terms[parts.col], "contribution": parts.data})
        return out.sort_values("contribution", ascending=False).reset_index(drop=True)


class BM25Searcher(BaseSearcher):
    """BM25 = tf-idf with (1) saturation of tf controlled by k1 and (2) document-length
    normalization controlled by b.

    score(q,d) = sum over query words t of
                 idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * |d| / avg|d|))
    """
    name = "bm25"

    def __init__(self, preprocess_query, k1=1.5, b=0.75):
        super().__init__(preprocess_query)
        self.k1, self.b = k1, b                           # can be changed later without refitting

    def fit(self, docs):
        vec = CountVectorizer(analyzer=split_tokens, dtype=np.float32)
        tf = vec.fit_transform(docs).tocsc()              # CSC = data stored column by column (word by word)
        self.n_docs = tf.shape[0]
        df = np.diff(tf.indptr)                           # in how many docs does each word appear
        self.idf = np.log((self.n_docs - df + 0.5) / (df + 0.5) + 1.0)
        self.doc_len = np.asarray(tf.sum(axis=1)).ravel() # words per document
        self.avg_len = self.doc_len.mean()
        self.tf, self.vocab = tf, vec.vocabulary_         # vocab: word -> column number
        return self

    def scores(self, query):
        scores = np.zeros(self.n_docs, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.doc_len / self.avg_len)   # one value per doc
        for term in set(self.preprocess_query(query).split()):
            j = self.vocab.get(term)
            if j is None:                                 # word never seen in the corpus
                continue
            s, e = self.tf.indptr[j], self.tf.indptr[j + 1]
            rows, tfs = self.tf.indices[s:e], self.tf.data[s:e]   # only docs that contain the word
            scores[rows] += self.idf[j] * tfs * (self.k1 + 1) / (tfs + norm[rows])
        return scores


# --------------------------------------------------------------------------
# Engine: the one object the GUI (member 7) uses
# --------------------------------------------------------------------------
class NewsSearchEngine:
    """Wraps all searchers and returns ready-to-display DataFrames.

    df must contain:
        heavy_col    preprocessed text (mode='heavy')   -> tfidf / bm25
        display_col  original text shown to the user
        label_col    category (optional but used for display / evaluation)
    heavy_fn: function raw text -> processed text, used for QUERIES.
    By default they come from preprocessing.py (same folder).
    """
    METHODS = ("tfidf", "bm25")

    def __init__(self, df, heavy_col="text_heavy", display_col="text", label_col="label", heavy_fn=None):
        if heavy_fn is None:
            from preprocessing import preprocess        # preprocessing.py (same folder)
            heavy_fn = lambda t: preprocess(t, "heavy")
        self.df = df.reset_index(drop=True)
        self.heavy_col = heavy_col
        self.display_col, self.label_col = display_col, label_col
        self.heavy_fn = heavy_fn
        self.searchers = {}

    def add_method(self, method, **kwargs):
        """Build one search method. kwargs go to the searcher (e.g. k1=1.2, b=0.6 for bm25)."""
        if method == "tfidf":
            s = TfidfSearcher(self.heavy_fn, **kwargs).fit(self.df[self.heavy_col])
        elif method == "bm25":
            s = BM25Searcher(self.heavy_fn, **kwargs).fit(self.df[self.heavy_col])
        else:
            raise ValueError(f"unknown method {method!r}; choose from {self.METHODS}")
        self.searchers[method] = s
        return self

    def search(self, query, k=10, method="bm25", snippet_chars=250):
        """Top-k articles as a DataFrame: rank, score, doc_id, label, snippet (+ id if present)."""
        idx, scores = self.searchers[method].search(query, k)
        out = self.df.iloc[idx].copy()
        out.insert(0, "rank", np.arange(1, len(out) + 1))
        out["score"] = scores
        out["doc_id"] = idx                                # position inside engine.df
        out["snippet"] = out[self.display_col].astype(str).str.slice(0, snippet_chars) + "..."
        cols = ["rank", "score", "doc_id"] + [c for c in ("id", self.label_col) if c in out.columns]
        return out[cols + ["snippet"]].reset_index(drop=True)

    def explain(self, query, doc_id, method="tfidf"):
        return self.searchers[method].explain(query, doc_id)


# --------------------------------------------------------------------------
# Evaluation metrics.  `rels` = list of 0/1 in ranked order (1 = relevant result)
# --------------------------------------------------------------------------
def precision_at_k(rels, k):
    """relevant results in the top k / k"""
    return float(np.sum(np.asarray(rels, dtype=float)[:k]) / k)


def recall_at_k(rels, k, total_relevant):
    """relevant results in the top k / all relevant documents that exist"""
    if total_relevant == 0:
        return 0.0
    return float(np.sum(np.asarray(rels, dtype=float)[:k]) / total_relevant)


def ndcg_at_k(rels, k, total_relevant):
    """Like precision, but a relevant result at rank 1 is worth more than at rank 10.
    gain at rank r = 1 / log2(r + 1);  NDCG = DCG / best possible DCG."""
    rels = np.asarray(rels, dtype=float)[:k]
    dcg = np.sum(rels / np.log2(np.arange(2, len(rels) + 2)))
    n_ideal = int(min(total_relevant, k))
    idcg = np.sum(1.0 / np.log2(np.arange(2, n_ideal + 2)))
    return float(dcg / idcg) if idcg > 0 else 0.0


def reciprocal_rank(rels):
    """1 / rank of the first relevant result (0 if none). Its mean over queries = MRR."""
    for i, r in enumerate(rels):
        if r:
            return 1.0 / (i + 1)
    return 0.0


def evaluate_category_relevance(engine, method, queries, k=10):
    """A result is relevant if it has the same category as the query's source article.
    queries: DataFrame with columns  query, label, pos  (pos = row of the source article).
    The source article itself is removed from the results."""
    labels = engine.df[engine.label_col].to_numpy()
    class_size = pd.Series(labels).value_counts()
    rows = []
    for q in queries.itertuples():
        res = engine.search(q.query, k=k + 1, method=method)
        res = res[res["doc_id"] != q.pos].head(k)
        rels = (labels[res["doc_id"].to_numpy()] == q.label).astype(int)
        total_rel = class_size[q.label] - 1
        rows.append({f"P@{k}": precision_at_k(rels, k),
                     f"NDCG@{k}": ndcg_at_k(rels, k, total_rel)})
    return pd.DataFrame(rows).mean()


def evaluate_known_item(engine, method, queries, k=10):
    """The query is the first words of ONE article; only that article is relevant.
    Recall@k = fraction of queries whose article appears in the top k (hit rate)."""
    rows = []
    for q in queries.itertuples():
        res = engine.search(q.query, k=k, method=method)
        rels = (res["doc_id"].to_numpy() == q.pos).astype(int)
        rows.append({f"Recall@{k}": recall_at_k(rels, k, 1),
                     f"NDCG@{k}": ndcg_at_k(rels, k, 1),
                     "MRR": reciprocal_rank(rels)})
    return pd.DataFrame(rows).mean()


def compare_methods(engine, methods, queries, k=10):
    """Both evaluations for every method -> two tables."""
    cat = pd.DataFrame({m: evaluate_category_relevance(engine, m, queries, k) for m in methods}).T
    known = pd.DataFrame({m: evaluate_known_item(engine, m, queries, k) for m in methods}).T
    return cat, known