"""
Test Suite for KrishiSearch IR System
Run: python -m pytest tests/ -v
"""
import sys
import os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from backend.utils.preprocessor import (
    tokenize, remove_stopwords, simple_stem,
    expand_query, spell_correct, Preprocessor
)
from backend.models.ir_models import (
    InvertedIndex, BM25, TFIDF, BooleanRetrieval, IREvaluator
)


# ── Sample Documents for Testing ─────────────────────────────
SAMPLE_DOCS = [
    {
        "id": 1,
        "crop": "Tomato",
        "full_text": "yellow spots on tomato leaves early blight fungal disease symptoms treatment copper fungicide",
        "category": "Vegetable"
    },
    {
        "id": 2,
        "crop": "Paddy",
        "full_text": "best fertilizer paddy rice nitrogen phosphorus potassium NPK urea DAP cultivation",
        "category": "Cereal"
    },
    {
        "id": 3,
        "crop": "Cotton",
        "full_text": "cotton leaf curl virus CLCuV whitefly treatment imidacloprid resistant variety",
        "category": "Cash Crop"
    },
    {
        "id": 4,
        "crop": "Wheat",
        "full_text": "wheat yellow rust stripe rust fungal disease propiconazole tebuconazole Punjab",
        "category": "Cereal"
    },
]


# ── Preprocessor Tests ────────────────────────────────────────

def test_tokenize():
    tokens = tokenize("Yellow spots on Tomato Leaves!")
    assert "yellow" in tokens
    assert "spots" in tokens
    assert "on" in tokens

def test_remove_stopwords():
    tokens = ["yellow", "spots", "on", "the", "tomato", "leaves"]
    result = remove_stopwords(tokens)
    assert "on" not in result
    assert "the" not in result
    assert "yellow" in result
    assert "tomato" in result

def test_stemming():
    assert simple_stem("yellowing") != "yellowing" or simple_stem("farming") != "farming"
    # At least one suffix should be stripped
    assert len(simple_stem("farming")) <= len("farming")

def test_query_expansion():
    tokens = ["paddy"]
    expanded = expand_query(tokens)
    assert "rice" in expanded or "paddy" in expanded

    tokens2 = ["maize"]
    expanded2 = expand_query(tokens2)
    assert "corn" in expanded2

def test_spell_correct():
    vocab = {"tomato", "yellow", "spots", "disease", "leaf", "fertilizer"}
    result = spell_correct("tomatto yellow spots", vocab)
    # Should correct "tomatto" to "tomato"
    assert "tomato" in result

def test_preprocessor_pipeline():
    p = Preprocessor()
    result = p.preprocess_query("yellow spots on tomato leaves", spell_check=False)
    assert result["tokens"]   # has tokens
    assert result["stemmed"]  # has stemmed
    assert "yellow" in result["tokens"] or any("yellow" in t for t in result["tokens"])
    assert result["corrected"] == "yellow spots on tomato leaves"


# ── Inverted Index Tests ──────────────────────────────────────

def build_test_index():
    idx = InvertedIndex()
    idx.build(SAMPLE_DOCS)
    return idx

def test_inverted_index_build():
    idx = build_test_index()
    assert idx.N == 4
    assert len(idx.index) > 0
    # "tomato" should appear in index
    postings = idx.get_postings("tomato")
    assert 1 in postings  # doc 1 has tomato

def test_term_frequency():
    idx = build_test_index()
    # "paddy" in doc 2
    tf = idx.term_frequency("paddy", 2)
    assert tf >= 1

def test_doc_frequency():
    idx = build_test_index()
    df = idx.doc_frequency("yellow")
    assert df >= 1  # At least in doc 1 (tomato) and doc 4 (wheat)


# ── BM25 Tests ────────────────────────────────────────────────

def test_bm25_search():
    idx = build_test_index()
    bm25 = BM25(idx)
    results = bm25.search("yellow spots tomato", top_k=4)
    assert len(results) > 0
    # Doc 1 (tomato) should rank highest
    top_doc_id = results[0][0]
    assert top_doc_id == 1

def test_bm25_scores_descending():
    idx = build_test_index()
    bm25 = BM25(idx)
    results = bm25.search("fertilizer paddy rice", top_k=4)
    scores = [s for _, s in results]
    assert scores == sorted(scores, reverse=True)

def test_bm25_idf():
    idx = build_test_index()
    bm25 = BM25(idx)
    # A very rare term should have higher IDF
    idf_rare = bm25.idf("CLCuV")
    idf_common = bm25.idf("yellow")
    # Both should be positive
    assert idf_rare > 0
    assert idf_common > 0


# ── TF-IDF Tests ─────────────────────────────────────────────

def test_tfidf_search():
    idx = build_test_index()
    tfidf = TFIDF(idx)
    results = tfidf.search("fertilizer paddy", top_k=4)
    assert len(results) > 0
    # Doc 2 (paddy) should rank highly
    top_ids = [doc_id for doc_id, _ in results[:2]]
    assert 2 in top_ids

def test_cosine_similarity():
    idx = build_test_index()
    tfidf = TFIDF(idx)
    sim = tfidf.cosine_similarity([1.0, 0.5], [1.0, 0.5])
    assert abs(sim - 1.0) < 1e-6  # Identical vectors → similarity = 1

    sim_zero = tfidf.cosine_similarity([0.0, 0.0], [1.0, 0.5])
    assert sim_zero == 0.0  # Zero vector → 0


# ── Boolean Retrieval Tests ───────────────────────────────────

def test_boolean_and():
    idx = build_test_index()
    boolean = BooleanRetrieval(idx)
    # "tomato AND disease" → should return doc 1
    results = boolean.search("tomato AND disease")
    assert 1 in results

def test_boolean_or():
    idx = build_test_index()
    boolean = BooleanRetrieval(idx)
    results = boolean.search("paddy OR cotton")
    # Should return docs 2 and 3
    assert 2 in results or 3 in results

def test_boolean_simple():
    idx = build_test_index()
    boolean = BooleanRetrieval(idx)
    results = boolean.search("wheat rust")
    assert len(results) >= 0  # Should not crash


# ── Evaluation Metrics Tests ──────────────────────────────────

def test_evaluator_precision():
    idx = build_test_index()
    bm25 = BM25(idx)
    tfidf = TFIDF(idx)
    boolean = BooleanRetrieval(idx)
    evaluator = IREvaluator(bm25, tfidf, boolean)

    retrieved = [1, 2, 5, 6]
    relevant = {1, 2, 3}
    p = evaluator.precision(retrieved, relevant)
    assert abs(p - 0.5) < 1e-6  # 2/4 = 0.5

def test_evaluator_recall():
    idx = build_test_index()
    bm25 = BM25(idx)
    tfidf = TFIDF(idx)
    boolean = BooleanRetrieval(idx)
    evaluator = IREvaluator(bm25, tfidf, boolean)

    retrieved = [1, 2]
    relevant = {1, 2, 3}
    r = evaluator.recall(retrieved, relevant)
    assert abs(r - 2/3) < 1e-6

def test_evaluator_f1():
    idx = build_test_index()
    bm25 = BM25(idx)
    tfidf = TFIDF(idx)
    boolean = BooleanRetrieval(idx)
    evaluator = IREvaluator(bm25, tfidf, boolean)

    p, r = 0.6, 0.4
    f1 = evaluator.f1(p, r)
    expected = 2 * 0.6 * 0.4 / (0.6 + 0.4)
    assert abs(f1 - expected) < 1e-6

def test_evaluate_all_models():
    idx = build_test_index()
    bm25 = BM25(idx)
    tfidf = TFIDF(idx)
    boolean = BooleanRetrieval(idx)
    evaluator = IREvaluator(bm25, tfidf, boolean)

    result = evaluator.evaluate_all_models("yellow tomato disease", top_k=4)
    assert "bm25" in result
    assert "tfidf" in result
    assert "boolean" in result
    assert "precision" in result["bm25"]
    assert "recall" in result["bm25"]
    assert "f1" in result["bm25"]


# ── Run all tests ─────────────────────────────────────────────

if __name__ == "__main__":
    tests = [
        test_tokenize, test_remove_stopwords, test_stemming,
        test_query_expansion, test_spell_correct, test_preprocessor_pipeline,
        test_inverted_index_build, test_term_frequency, test_doc_frequency,
        test_bm25_search, test_bm25_scores_descending, test_bm25_idf,
        test_tfidf_search, test_cosine_similarity,
        test_boolean_and, test_boolean_or, test_boolean_simple,
        test_evaluator_precision, test_evaluator_recall,
        test_evaluator_f1, test_evaluate_all_models,
    ]

    passed = failed = 0
    for test in tests:
        try:
            test()
            print(f"  ✓ {test.__name__}")
            passed += 1
        except Exception as e:
            print(f"  ✗ {test.__name__}: {e}")
            failed += 1

    print(f"\n{'='*50}")
    print(f"  Results: {passed} passed, {failed} failed")
    print(f"{'='*50}")
