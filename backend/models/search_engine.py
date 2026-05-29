"""
Search Engine Core
Orchestrates: InvertedIndex → BM25 / TF-IDF / Boolean → Ranked Results
"""
import sqlite3
from .database import get_connection
from .ir_models import InvertedIndex, BM25, TFIDF, BooleanRetrieval, IREvaluator
from ..utils.preprocessor import Preprocessor


class SearchEngine:
    def __init__(self):
        self.preprocessor = Preprocessor()
        self.inv_index = InvertedIndex()
        self.bm25 = None
        self.tfidf = None
        self.boolean = None
        self.evaluator = None
        self._ready = False

    # ── Bootstrap ─────────────────────────────────────────────────────────────

    def build_index(self):
        """Load documents from DB and build all IR models."""
        conn = get_connection()
        rows = conn.execute("SELECT * FROM documents").fetchall()
        conn.close()

        documents = [dict(r) for r in rows]
        if not documents:
            print("[SearchEngine] No documents found in database.")
            return

        self.inv_index.build(documents)
        self.bm25 = BM25(self.inv_index)
        self.tfidf = TFIDF(self.inv_index)
        self.boolean = BooleanRetrieval(self.inv_index)
        self.evaluator = IREvaluator(self.bm25, self.tfidf, self.boolean)
        self._ready = True
        print(f"[SearchEngine] Index built: {len(documents)} documents, "
              f"{len(self.inv_index.index)} unique terms.")

    # ── Main Search ───────────────────────────────────────────────────────────

    def search(self, query: str, model: str = "bm25", top_k: int = 10,
               category: str = None, session_id: str = None) -> dict:
        if not self._ready:
            self.build_index()

        proc = self.preprocessor.preprocess_query(query)

        # Model selection
        if model == "bm25":
            raw = self.bm25.search(query, top_k * 2)
        elif model == "tfidf":
            raw = self.tfidf.search(query, top_k * 2)
        elif model == "boolean":
            ids = self.boolean.search(query)
            raw = [(i, 1.0) for i in ids[:top_k * 2]]
        else:
            raw = self.bm25.search(query, top_k * 2)

        # Fetch documents and apply category filter
        results = []
        for doc_id, score in raw:
            doc = self.inv_index.doc_store.get(doc_id)
            if not doc:
                doc = self._fetch_doc(doc_id)
            if not doc:
                continue
            if category and category.lower() not in (doc.get("category") or "").lower():
                if category.lower() not in (doc.get("crop") or "").lower():
                    continue
            results.append({**doc, "score": round(score, 6),
                            "relevance_pct": min(100, round(score * 100, 1))})
            if len(results) >= top_k:
                break

        # Log search
        self._log_search(query, len(results), model, session_id)
        self._update_suggestions(query)

        return {
            "query": query,
            "corrected_query": proc["corrected"],
            "tokens": proc["tokens"],
            "expanded_tokens": proc["expanded"],
            "model": model,
            "total": len(results),
            "results": results,
        }

    def compare_models(self, query: str, top_k: int = 5) -> dict:
        """Run all models on the same query for comparison."""
        if not self._ready:
            self.build_index()

        bm25_raw = self.bm25.search(query, top_k)
        tfidf_raw = self.tfidf.search(query, top_k)
        bool_ids = self.boolean.search(query)[:top_k]

        evaluation = self.evaluator.evaluate_all_models(query, top_k)

        def enrich(raw_list):
            out = []
            for doc_id, score in raw_list:
                doc = self.inv_index.doc_store.get(doc_id) or self._fetch_doc(doc_id)
                if doc:
                    out.append({**doc, "score": round(score, 6)})
            return out

        return {
            "query": query,
            "bm25": enrich(bm25_raw),
            "tfidf": enrich(tfidf_raw),
            "boolean": [
                {**(self.inv_index.doc_store.get(i) or {}), "score": 1.0}
                for i in bool_ids
            ],
            "evaluation": evaluation,
        }

    def get_suggestions(self, prefix: str, limit: int = 8) -> list:
        conn = get_connection()
        rows = conn.execute(
            "SELECT query FROM query_suggestions WHERE query LIKE ? "
            "ORDER BY frequency DESC LIMIT ?",
            (prefix + "%", limit)
        ).fetchall()
        conn.close()
        return [r["query"] for r in rows]

    def get_history(self, session_id: str, limit: int = 10) -> list:
        conn = get_connection()
        rows = conn.execute(
            "SELECT query, model_used, results_count, timestamp FROM search_history "
            "WHERE session_id = ? ORDER BY timestamp DESC LIMIT ?",
            (session_id, limit)
        ).fetchall()
        conn.close()
        return [dict(r) for r in rows]

    def get_index_stats(self) -> dict:
        return {
            "total_documents": self.inv_index.N,
            "unique_terms": len(self.inv_index.index),
            "avg_doc_length": round(
                sum(self.inv_index.doc_lengths.values()) /
                max(len(self.inv_index.doc_lengths), 1), 2
            ),
        }

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _fetch_doc(self, doc_id: int) -> dict | None:
        conn = get_connection()
        row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
        conn.close()
        return dict(row) if row else None

    def _log_search(self, query, count, model, session_id):
        try:
            conn = get_connection()
            conn.execute(
                "INSERT INTO search_history (query, results_count, model_used, session_id) "
                "VALUES (?,?,?,?)", (query, count, model, session_id)
            )
            conn.commit()
            conn.close()
        except Exception:
            pass

    def _update_suggestions(self, query: str):
        try:
            conn = get_connection()
            existing = conn.execute(
                "SELECT id, frequency FROM query_suggestions WHERE query = ?", (query,)
            ).fetchone()
            if existing:
                conn.execute(
                    "UPDATE query_suggestions SET frequency = frequency + 1, "
                    "last_used = CURRENT_TIMESTAMP WHERE id = ?", (existing["id"],)
                )
            else:
                conn.execute(
                    "INSERT INTO query_suggestions (query) VALUES (?)", (query,)
                )
            conn.commit()
            conn.close()
        except Exception:
            pass


# Singleton instance
_engine = None


def get_engine() -> SearchEngine:
    global _engine
    if _engine is None:
        _engine = SearchEngine()
        _engine.build_index()
    return _engine
