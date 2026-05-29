"""
Database initialization and schema for Farmer Support Search Engine
"""
import sqlite3
import json
import os

DB_PATH = os.path.join(os.path.dirname(__file__), '..', 'database', 'farmer_search.db')

SCHEMA = """
CREATE TABLE IF NOT EXISTS documents (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    crop TEXT NOT NULL,
    category TEXT,
    disease TEXT,
    symptoms TEXT,
    causes TEXT,
    treatment TEXT,
    prevention TEXT,
    fertilizer TEXT,
    weather_advisory TEXT,
    market_price TEXT,
    government_scheme TEXT,
    keywords TEXT,
    region TEXT,
    season TEXT,
    full_text TEXT,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS inverted_index (
    term TEXT NOT NULL,
    doc_id INTEGER NOT NULL,
    term_frequency INTEGER DEFAULT 1,
    positions TEXT,
    PRIMARY KEY (term, doc_id),
    FOREIGN KEY (doc_id) REFERENCES documents(id)
);

CREATE TABLE IF NOT EXISTS search_history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    results_count INTEGER,
    model_used TEXT,
    session_id TEXT,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS query_suggestions (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT NOT NULL,
    frequency INTEGER DEFAULT 1,
    last_used TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);

CREATE TABLE IF NOT EXISTS synonyms (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    term TEXT NOT NULL,
    synonym TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS evaluation_log (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    query TEXT,
    model TEXT,
    precision_score REAL,
    recall_score REAL,
    f1_score REAL,
    map_score REAL,
    timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP
);
"""

SYNONYMS = [
    ("disease", "infection"), ("disease", "blight"), ("disease", "rot"), ("disease", "wilt"),
    ("fertilizer", "nutrient"), ("fertilizer", "manure"), ("fertilizer", "compost"),
    ("pest", "insect"), ("pest", "bug"), ("pest", "infestation"),
    ("treatment", "cure"), ("treatment", "remedy"), ("treatment", "control"),
    ("yellow", "yellowing"), ("spot", "spots"), ("spot", "lesion"),
    ("paddy", "rice"), ("maize", "corn"), ("groundnut", "peanut"),
    ("price", "rate"), ("price", "cost"), ("market", "mandi"), ("market", "APMC"),
    ("weather", "forecast"), ("weather", "climate"), ("weather", "rain"),
    ("government", "scheme"), ("government", "yojana"), ("government", "program"),
]


def get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db():
    conn = get_connection()
    conn.executescript(SCHEMA)
    conn.commit()

    # Load synonyms
    for term, syn in SYNONYMS:
        conn.execute(
            "INSERT OR IGNORE INTO synonyms (term, synonym) VALUES (?, ?)", (term, syn)
        )
        conn.execute(
            "INSERT OR IGNORE INTO synonyms (term, synonym) VALUES (?, ?)", (syn, term)
        )

    # Load dataset
    data_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'agricultural_dataset.json')
    with open(data_path, 'r') as f:
        records = json.load(f)

    existing = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
    if existing == 0:
        for rec in records:
            full_text = " ".join(filter(None, [
                rec.get("crop", ""), rec.get("disease", ""), rec.get("symptoms", ""),
                rec.get("causes", ""), rec.get("treatment", ""), rec.get("prevention", ""),
                rec.get("fertilizer", ""), rec.get("weather_advisory", ""),
                rec.get("market_price", ""), rec.get("government_scheme", ""),
                rec.get("keywords", ""), rec.get("region", ""), rec.get("season", "")
            ]))
            conn.execute("""
                INSERT INTO documents 
                (crop, category, disease, symptoms, causes, treatment, prevention, 
                 fertilizer, weather_advisory, market_price, government_scheme, 
                 keywords, region, season, full_text)
                VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)
            """, (
                rec["crop"], rec["category"], rec["disease"], rec["symptoms"],
                rec["causes"], rec["treatment"], rec["prevention"], rec["fertilizer"],
                rec["weather_advisory"], rec["market_price"], rec["government_scheme"],
                rec["keywords"], rec["region"], rec["season"], full_text
            ))

    conn.commit()
    conn.close()
    print(f"[DB] Initialized at {DB_PATH}")


if __name__ == "__main__":
    init_db()
