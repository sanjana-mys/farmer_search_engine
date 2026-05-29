"""
Information Retrieval Models
Implements: Boolean Retrieval, Vector Space Model, TF-IDF, BM25, Inverted Index, Cosine Similarity
"""
import math
import json
from collections import defaultdict, Counter
from ..utils.preprocessor import Preprocessor


# ─────────────────────────────────────────────────────────────────────────────
# Inverted Index
# ─────────────────────────────────────────────────────────────────────────────

class InvertedIndex:
    """
    Inverted Index: term → {doc_id: [positions]}
    Supports positional queries and efficient Boolean retrieval.
    """
    def __init__(self):
        self.index: dict = defaultdict(lambda: defaultdict(list))
        self.doc_lengths: dict = {}          # doc_id → token count
        self.doc_store: dict = {}            # doc_id → raw document dict
        self.preprocessor = Preprocessor()
        self.N = 0                           # total documents

    def build(self, documents: list):
        """Build index from list of document dicts."""
        self.N = len(documents)
        all_texts = []

        for doc in documents:
            self.doc_store[doc["id"]] = doc
            text = doc.get("full_text", "")
            all_texts.append(text)

        self.preprocessor.build_vocabulary(all_texts)

        for doc in documents:
            doc_id = doc["id"]
            text = doc.get("full_text", "")
            tokens = self.preprocessor.preprocess(text)
            self.doc_lengths[doc_id] = len(tokens)
            for pos, term in enumerate(tokens):
                self.index[term][doc_id].append(pos)

    def get_postings(self, term: str) -> dict:
        """Return posting list for a term."""
        stemmed = self.preprocessor.preprocess(term)
        if not stemmed:
            return {}
        return dict(self.index.get(stemmed[0], {}))

    def doc_frequency(self, term: str) -> int:
        stemmed = self.preprocessor.preprocess(term)
        if not stemmed:
            return 0
        return len(self.index.get(stemmed[0], {}))

    def term_frequency(self, term: str, doc_id: int) -> int:
        stemmed = self.preprocessor.preprocess(term)
        if not stemmed:
            return 0
        return len(self.index.get(stemmed[0], {}).get(doc_id, []))

    def to_dict(self) -> dict:
        return {
            term: dict(postings)
            for term, postings in self.index.items()
        }


# ─────────────────────────────────────────────────────────────────────────────
# Boolean Retrieval
# ─────────────────────────────────────────────────────────────────────────────

class BooleanRetrieval:
    """
    Boolean Retrieval Model: AND, OR, NOT operations on posting lists.
    Supports queries like: "tomato AND disease NOT fungal"
    """
    def __init__(self, inverted_index: InvertedIndex):
        self.index = inverted_index

    def search(self, query: str) -> list:
        """Parse boolean query and return matching doc_ids."""
        query = query.strip()
        # Detect boolean operators
        if " AND " in query.upper() or " OR " in query.upper() or " NOT " in query.upper():
            return self._parse_boolean(query)
        else:
            # Default: AND of all terms
            terms = self.index.preprocessor.preprocess(query, expand=False)
            if not terms:
                return []
            result_set = set(self.index.get_postings(terms[0]).keys())
            for term in terms[1:]:
                postings = set(self.index.get_postings(term).keys())
                result_set &= postings
            if not result_set:
                # Fallback to OR
                result_set = set()
                for term in terms:
                    result_set |= set(self.index.get_postings(term).keys())
            return list(result_set)

    def _parse_boolean(self, query: str) -> list:
        parts = query.upper().split()
        all_docs = set(self.index.doc_store.keys())
        result = None
        current_op = "OR"
        i = 0
        while i < len(parts):
            word = parts[i]
            if word in ("AND", "OR", "NOT"):
                current_op = word
            else:
                orig_word = query.split()[i].lower()
                postings = set(self.index.get_postings(orig_word).keys())
                if result is None:
                    result = postings
                elif current_op == "AND":
                    result &= postings
                elif current_op == "OR":
                    result |= postings
                elif current_op == "NOT":
                    result -= postings
                current_op = "AND"
            i += 1
        return list(result or set())


# ─────────────────────────────────────────────────────────────────────────────
# TF-IDF + Vector Space Model
# ─────────────────────────────────────────────────────────────────────────────

class TFIDF:
    """
    TF-IDF Scoring with Cosine Similarity (Vector Space Model).
    tf(t,d) = freq / doc_length  (normalized)
    idf(t)  = log(N / (df+1)) + 1
    """
    def __init__(self, inverted_index: InvertedIndex):
        self.index = inverted_index
        self.idf_cache: dict = {}

    def idf(self, term: str) -> float:
        if term in self.idf_cache:
            return self.idf_cache[term]
        df = self.index.doc_frequency(term)
        score = math.log((self.index.N + 1) / (df + 1)) + 1.0
        self.idf_cache[term] = score
        return score

    def tf(self, term: str, doc_id: int) -> float:
        freq = self.index.term_frequency(term, doc_id)
        doc_len = self.index.doc_lengths.get(doc_id, 1)
        return freq / doc_len if doc_len else 0.0

    def tfidf(self, term: str, doc_id: int) -> float:
        return self.tf(term, doc_id) * self.idf(term)

    def document_vector(self, doc_id: int, terms: list) -> list:
        return [self.tfidf(t, doc_id) for t in terms]

    def query_vector(self, terms: list) -> list:
        """TF of query terms weighted by IDF."""
        term_counts = Counter(terms)
        total = sum(term_counts.values())
        return [(term_counts[t] / total) * self.idf(t) for t in terms]

    def cosine_similarity(self, vec_a: list, vec_b: list) -> float:
        dot = sum(a * b for a, b in zip(vec_a, vec_b))
        norm_a = math.sqrt(sum(a * a for a in vec_a))
        norm_b = math.sqrt(sum(b * b for b in vec_b))
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return dot / (norm_a * norm_b)

    def search(self, query: str, top_k: int = 10) -> list:
        """Return ranked (doc_id, score) list using TF-IDF cosine similarity."""
        terms = self.index.preprocessor.preprocess(query, expand=True)
        if not terms:
            return []

        # Gather candidate documents
        candidates = set()
        for term in terms:
            candidates |= set(self.index.get_postings(term).keys())

        if not candidates:
            return []

        q_vec = self.query_vector(terms)
        scores = []
        for doc_id in candidates:
            d_vec = self.document_vector(doc_id, terms)
            sim = self.cosine_similarity(q_vec, d_vec)
            if sim > 0:
                scores.append((doc_id, sim))

        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
# BM25
# ─────────────────────────────────────────────────────────────────────────────

class BM25:
    """
    Okapi BM25 Ranking Algorithm.
    score(q,d) = Σ IDF(t) * tf(t,d)*(k1+1) / (tf(t,d) + k1*(1-b+b*dl/avgdl))
    k1=1.5, b=0.75 (standard defaults)
    """
    def __init__(self, inverted_index: InvertedIndex, k1: float = 1.5, b: float = 0.75):
        self.index = inverted_index
        self.k1 = k1
        self.b = b
        self.avgdl = self._compute_avgdl()

    def _compute_avgdl(self) -> float:
        if not self.index.doc_lengths:
            return 1.0
        return sum(self.index.doc_lengths.values()) / len(self.index.doc_lengths)

    def idf(self, term: str) -> float:
        df = self.index.doc_frequency(term)
        N = self.index.N
        return math.log((N - df + 0.5) / (df + 0.5) + 1.0)

    def score_doc(self, terms: list, doc_id: int) -> float:
        score = 0.0
        dl = self.index.doc_lengths.get(doc_id, 1)
        for term in terms:
            tf = self.index.term_frequency(term, doc_id)
            if tf == 0:
                continue
            idf = self.idf(term)
            numerator = tf * (self.k1 + 1)
            denominator = tf + self.k1 * (1 - self.b + self.b * dl / self.avgdl)
            score += idf * (numerator / denominator)
        return score

    def search(self, query: str, top_k: int = 10) -> list:
        """Return ranked (doc_id, score) list using BM25."""
        terms = self.index.preprocessor.preprocess(query, expand=True)
        if not terms:
            return []

        candidates = set()
        for term in terms:
            candidates |= set(self.index.get_postings(term).keys())

        if not candidates:
            return []

        scores = [(doc_id, self.score_doc(terms, doc_id)) for doc_id in candidates]
        scores = [(did, s) for did, s in scores if s > 0]
        scores.sort(key=lambda x: x[1], reverse=True)
        return scores[:top_k]


# ─────────────────────────────────────────────────────────────────────────────
# Evaluation Metrics
# ─────────────────────────────────────────────────────────────────────────────

class IREvaluator:
    """
    Computes Precision, Recall, F1, MAP for IR evaluation.
    Uses pseudo-relevance: top-3 BM25 results treated as relevant.
    """
    def __init__(self, bm25: BM25, tfidf: TFIDF, boolean: BooleanRetrieval):
        self.bm25 = bm25
        self.tfidf = tfidf
        self.boolean = boolean

    def _get_relevant(self, query: str, top_n: int = 3) -> set:
        """Get pseudo-relevant set using BM25 top-N."""
        results = self.bm25.search(query, top_k=top_n)
        return {doc_id for doc_id, _ in results}

    def precision(self, retrieved: list, relevant: set) -> float:
        if not retrieved:
            return 0.0
        return len(set(retrieved) & relevant) / len(retrieved)

    def recall(self, retrieved: list, relevant: set) -> float:
        if not relevant:
            return 0.0
        return len(set(retrieved) & relevant) / len(relevant)

    def f1(self, p: float, r: float) -> float:
        if p + r == 0:
            return 0.0
        return 2 * p * r / (p + r)

    def average_precision(self, retrieved: list, relevant: set) -> float:
        """AP for a single query."""
        score = 0.0
        hits = 0
        for k, doc_id in enumerate(retrieved, 1):
            if doc_id in relevant:
                hits += 1
                score += hits / k
        return score / len(relevant) if relevant else 0.0

    def evaluate_all_models(self, query: str, top_k: int = 10) -> dict:
        relevant = self._get_relevant(query, top_n=3)

        bm25_results = [did for did, _ in self.bm25.search(query, top_k)]
        tfidf_results = [did for did, _ in self.tfidf.search(query, top_k)]
        bool_results = self.boolean.search(query)[:top_k]

        def metrics(retrieved):
            p = self.precision(retrieved, relevant)
            r = self.recall(retrieved, relevant)
            f = self.f1(p, r)
            ap = self.average_precision(retrieved, relevant)
            return {"precision": round(p, 4), "recall": round(r, 4),
                    "f1": round(f, 4), "ap": round(ap, 4)}

        return {
            "query": query,
            "relevant_count": len(relevant),
            "bm25": {"results": bm25_results, **metrics(bm25_results)},
            "tfidf": {"results": tfidf_results, **metrics(tfidf_results)},
            "boolean": {"results": bool_results, **metrics(bool_results)},
        }
