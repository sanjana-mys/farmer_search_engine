"""
Flask API Routes for Farmer Support Search Engine
"""
import uuid
from flask import Blueprint, request, jsonify, session
from ..models.search_engine import get_engine
from ..models.database import get_connection

search_bp = Blueprint("search", __name__)
admin_bp = Blueprint("admin", __name__)


def get_session_id():
    if "session_id" not in session:
        session["session_id"] = str(uuid.uuid4())
    return session["session_id"]


# ── Search Endpoints ──────────────────────────────────────────────────────────

@search_bp.route("/search", methods=["GET"])
def search():
    query = request.args.get("q", "").strip()
    model = request.args.get("model", "bm25")
    top_k = min(int(request.args.get("top_k", 10)), 50)
    category = request.args.get("category", None)

    if not query:
        return jsonify({"error": "Query parameter 'q' is required"}), 400

    engine = get_engine()
    results = engine.search(query, model=model, top_k=top_k,
                            category=category, session_id=get_session_id())
    return jsonify(results)


@search_bp.route("/compare", methods=["GET"])
def compare_models():
    query = request.args.get("q", "").strip()
    if not query:
        return jsonify({"error": "Query parameter 'q' is required"}), 400

    engine = get_engine()
    results = engine.compare_models(query, top_k=5)
    return jsonify(results)


@search_bp.route("/suggest", methods=["GET"])
def suggest():
    prefix = request.args.get("q", "").strip()
    if not prefix:
        return jsonify([])

    engine = get_engine()
    suggestions = engine.get_suggestions(prefix)

    # Also add keyword-based suggestions from known terms
    keyword_suggestions = [
        "yellow spots on tomato leaves",
        "best fertilizer for paddy",
        "cotton leaf curl treatment",
        "wheat yellow rust control",
        "maize fall armyworm treatment",
        "banana wilt disease",
        "groundnut leaf spot remedy",
        "paddy blast disease management",
        "government scheme for farmers",
        "tomato market price today",
        "weather advisory for kharif crops",
        "PM-KISAN eligibility",
    ]
    all_suggestions = list({s for s in (suggestions + keyword_suggestions)
                            if prefix.lower() in s.lower()})[:8]
    return jsonify(all_suggestions)


@search_bp.route("/history", methods=["GET"])
def history():
    engine = get_engine()
    hist = engine.get_history(get_session_id())
    return jsonify(hist)


@search_bp.route("/stats", methods=["GET"])
def stats():
    engine = get_engine()
    return jsonify(engine.get_index_stats())


@search_bp.route("/document/<int:doc_id>", methods=["GET"])
def get_document(doc_id):
    conn = get_connection()
    row = conn.execute("SELECT * FROM documents WHERE id = ?", (doc_id,)).fetchone()
    conn.close()
    if not row:
        return jsonify({"error": "Document not found"}), 404
    return jsonify(dict(row))


@search_bp.route("/categories", methods=["GET"])
def get_categories():
    conn = get_connection()
    rows = conn.execute(
        "SELECT DISTINCT category FROM documents WHERE category != 'N/A' ORDER BY category"
    ).fetchall()
    conn.close()
    return jsonify([r["category"] for r in rows])


# ── Admin Endpoints ───────────────────────────────────────────────────────────

@admin_bp.route("/documents", methods=["GET"])
def list_documents():
    conn = get_connection()
    rows = conn.execute(
        "SELECT id, crop, disease, category, created_at FROM documents ORDER BY id"
    ).fetchall()
    conn.close()
    return jsonify([dict(r) for r in rows])


@admin_bp.route("/documents", methods=["POST"])
def add_document():
    data = request.get_json()
    required = ["crop", "disease", "symptoms"]
    for field in required:
        if not data.get(field):
            return jsonify({"error": f"Field '{field}' is required"}), 400

    full_text = " ".join(str(data.get(f, "")) for f in [
        "crop", "disease", "symptoms", "causes", "treatment",
        "prevention", "fertilizer", "weather_advisory",
        "market_price", "government_scheme", "keywords"
    ])

    conn = get_connection()
    cursor = conn.execute("""
        INSERT INTO documents 
        (crop, category, disease, symptoms, causes, treatment, prevention,
         fertilizer, weather_advisory, market_price, government_scheme,
         keywords, region, season, full_text)
        VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
    """, (
        data.get("crop"), data.get("category", "General"),
        data.get("disease", "N/A"), data.get("symptoms", ""),
        data.get("causes", ""), data.get("treatment", ""),
        data.get("prevention", ""), data.get("fertilizer", ""),
        data.get("weather_advisory", ""), data.get("market_price", ""),
        data.get("government_scheme", ""), data.get("keywords", ""),
        data.get("region", "All India"), data.get("season", "All seasons"),
        full_text
    ))
    conn.commit()
    new_id = cursor.lastrowid
    conn.close()

    # Rebuild index
    engine = get_engine()
    engine._ready = False
    engine.build_index()

    return jsonify({"message": "Document added", "id": new_id}), 201


@admin_bp.route("/documents/<int:doc_id>", methods=["DELETE"])
def delete_document(doc_id):
    conn = get_connection()
    conn.execute("DELETE FROM documents WHERE id = ?", (doc_id,))
    conn.commit()
    conn.close()

    engine = get_engine()
    engine._ready = False
    engine.build_index()

    return jsonify({"message": "Document deleted"})


@admin_bp.route("/evaluation", methods=["GET"])
def get_evaluation():
    query = request.args.get("q", "best fertilizer for paddy")
    engine = get_engine()
    result = engine.evaluator.evaluate_all_models(query, top_k=10)
    return jsonify(result)
