# 🌾 KrishiSearch — Farmer Support Search Engine

> A multi-model Information Retrieval system for agricultural knowledge  
> Research Project | Information Retrieval | NLP | Python Flask

---

## 📋 Table of Contents

1. [Project Overview](#project-overview)
2. [IR Models Implemented](#ir-models-implemented)
3. [System Architecture](#system-architecture)
4. [Folder Structure](#folder-structure)
5. [Database Schema](#database-schema)
6. [Quick Start](#quick-start)
7. [API Reference](#api-reference)
8. [IR Pipeline](#ir-pipeline)
9. [Evaluation Metrics](#evaluation-metrics)
10. [Dataset](#dataset)
11. [Research Notes](#research-notes)
12. [Deployment](#deployment)

---

## Project Overview

KrishiSearch is a domain-specific search engine for agricultural knowledge that implements and compares multiple IR models. It helps farmers find information about:

- 🦠 **Crop diseases** — symptoms, causes, treatment
- 🌱 **Fertilizer recommendations** — NPK, organic, micronutrients
- 🐛 **Pest control** — identification and management
- 🌦️ **Weather advisories** — crop-specific seasonal guidance
- 💰 **Market prices** — MSP, APMC, eNAM rates
- 📋 **Government schemes** — PMFBY, PM-KISAN, RKVY, etc.

---

## IR Models Implemented

| Model | Class | Description |
|-------|-------|-------------|
| **Inverted Index** | `InvertedIndex` | Core data structure: term → {doc_id: [positions]} |
| **Boolean Retrieval** | `BooleanRetrieval` | AND/OR/NOT set operations on posting lists |
| **TF-IDF** | `TFIDF` | Term frequency × inverse document frequency |
| **Vector Space Model** | `TFIDF` | Documents as TF-IDF vectors in n-dimensional space |
| **Cosine Similarity** | `TFIDF.cosine_similarity` | Angle between query and document vectors |
| **BM25** | `BM25` | Okapi BM25 probabilistic ranking (k₁=1.5, b=0.75) |
| **Query Expansion** | `expand_query` | Agricultural synonym expansion |
| **Stemming** | `simple_stem` | Porter-like suffix stripping |
| **Spell Correction** | `spell_correct` | Edit-distance-1 correction |
| **Stopword Removal** | `remove_stopwords` | 100+ English stop words |

### Evaluation Metrics

| Metric | Formula | Implementation |
|--------|---------|----------------|
| **Precision** | Relevant Retrieved / Total Retrieved | `IREvaluator.precision()` |
| **Recall** | Relevant Retrieved / Total Relevant | `IREvaluator.recall()` |
| **F1-Score** | 2·P·R / (P+R) | `IREvaluator.f1()` |
| **MAP** | Mean Average Precision | `IREvaluator.average_precision()` |

---

## System Architecture

```
USER QUERY
    │
    ▼
┌─────────────────────────────────────────┐
│         NLP PREPROCESSING               │
│  Tokenize → Stop Words → Stem → Expand  │
└──────────────────┬──────────────────────┘
                   │
    ┌──────────────┼──────────────┐
    ▼              ▼              ▼
 BM25           TF-IDF        Boolean
Ranking         + VSM        Retrieval
    │              │              │
    └──────────────┴──────────────┘
                   │
         ┌─────────────────┐
         │  Inverted Index  │
         │ (SQLite backend) │
         └────────┬────────┘
                  ▼
         Ranked Results +
         Evaluation Metrics
```

---

## Folder Structure

```
farmer_search_engine/
├── app.py                          # Flask application entry point
├── requirements.txt
├── README.md
│
├── backend/
│   ├── __init__.py
│   ├── models/
│   │   ├── __init__.py
│   │   ├── database.py             # SQLite schema + init
│   │   ├── ir_models.py            # BM25, TF-IDF, Boolean, Evaluator
│   │   └── search_engine.py        # Orchestration layer
│   ├── routes/
│   │   ├── __init__.py
│   │   └── api.py                  # Flask REST endpoints
│   └── utils/
│       ├── __init__.py
│       └── preprocessor.py         # NLP pipeline
│
├── frontend/
│   ├── templates/
│   │   ├── index.html              # Main search page
│   │   ├── compare.html            # Model comparison page
│   │   ├── admin.html              # Admin panel
│   │   └── about.html              # Research documentation
│   └── static/
│       ├── css/
│       │   └── main.css
│       └── js/
│           └── search.js
│
├── backend/data/
│   └── agricultural_dataset.json   # 15 crop/disease documents
│
├── database/
│   └── farmer_search.db            # SQLite (auto-created)
│
└── tests/
    ├── __init__.py
    └── test_ir_models.py           # 21 unit tests (all passing)
```

---

## Database Schema

### `documents` table
| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Auto-increment |
| crop | TEXT | Crop name (Tomato, Paddy...) |
| category | TEXT | Cereal/Vegetable/Cash Crop/Fruit... |
| disease | TEXT | Disease name |
| symptoms | TEXT | Observable symptoms |
| causes | TEXT | Disease/pest causes |
| treatment | TEXT | Treatment methods |
| prevention | TEXT | Preventive measures |
| fertilizer | TEXT | Fertilizer recommendations |
| weather_advisory | TEXT | Seasonal/weather guidance |
| market_price | TEXT | Current price range/MSP |
| government_scheme | TEXT | Relevant govt schemes |
| keywords | TEXT | Search keywords |
| region | TEXT | Geographic region |
| season | TEXT | Kharif/Rabi/All |
| full_text | TEXT | Concatenated searchable text |
| created_at | TIMESTAMP | Creation time |

### `inverted_index` table
| Column | Type | Description |
|--------|------|-------------|
| term | TEXT | Stemmed term |
| doc_id | INTEGER FK | Document reference |
| term_frequency | INTEGER | Count in document |
| positions | TEXT | JSON position list |

### `search_history` table
| Column | Type | Description |
|--------|------|-------------|
| id | INTEGER PK | Auto-increment |
| query | TEXT | User query |
| results_count | INTEGER | Number of results |
| model_used | TEXT | bm25/tfidf/boolean |
| session_id | TEXT | Browser session |
| timestamp | TIMESTAMP | Search time |

### `query_suggestions` table
| Column | Type | Description |
|--------|------|-------------|
| query | TEXT | Query string |
| frequency | INTEGER | How often searched |
| last_used | TIMESTAMP | Last search time |

---

## Quick Start

### 1. Clone / Extract project
```bash
cd farmer_search_engine
```

### 2. Create virtual environment
```bash
python -m venv venv
source venv/bin/activate      # Linux/Mac
venv\Scripts\activate         # Windows
```

### 3. Install dependencies
```bash
pip install flask
```

### 4. Run the application
```bash
python app.py
```

### 5. Open in browser
```
http://localhost:5000
```

### 6. Run tests
```bash
python tests/test_ir_models.py
```

---

## API Reference

### Search Endpoints

#### `GET /api/search`
Search using a specified IR model.

**Parameters:**
| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| q | string | required | Search query |
| model | string | bm25 | `bm25`, `tfidf`, `boolean` |
| top_k | integer | 10 | Max results (max 50) |
| category | string | — | Filter by crop category |

**Example:**
```
GET /api/search?q=yellow+spots+tomato&model=bm25&top_k=5
```

**Response:**
```json
{
  "query": "yellow spots tomato",
  "corrected_query": "yellow spots tomato",
  "tokens": ["yellow", "spot", "tomato"],
  "expanded_tokens": ["yellow", "spot", "tomato", "yellowing", "spots"],
  "model": "bm25",
  "total": 3,
  "results": [
    {
      "id": 1,
      "crop": "Tomato",
      "disease": "Early Blight",
      "symptoms": "Yellow spots on tomato leaves...",
      "score": 15.26,
      "relevance_pct": 100
    }
  ]
}
```

#### `GET /api/compare`
Run all three IR models and return evaluation metrics.

```
GET /api/compare?q=cotton+leaf+curl
```

#### `GET /api/suggest`
Autocomplete suggestions based on prefix.

```
GET /api/suggest?q=tomato
```

#### `GET /api/stats`
Index statistics.

```json
{
  "total_documents": 15,
  "unique_terms": 687,
  "avg_doc_length": 116.2
}
```

### Admin Endpoints

#### `POST /api/admin/documents`
Add a new document (rebuilds index automatically).

```json
{
  "crop": "Maize",
  "category": "Cereal",
  "disease": "Downy Mildew",
  "symptoms": "White downy growth on leaves...",
  "treatment": "Metalaxyl fungicide...",
  "keywords": "maize downy mildew white growth"
}
```

#### `DELETE /api/admin/documents/{id}`
Delete document and rebuild index.

#### `GET /api/admin/evaluation`
Get live precision/recall/F1/MAP for all models.

---

## IR Pipeline

### Query Processing Flow

```
Input: "yellow spotz on tomatoo leavs"
         │
         ▼
1. SPELL CORRECT
   → "yellow spots on tomato leaves"
         │
         ▼
2. TOKENIZE
   → ["yellow", "spots", "on", "tomato", "leaves"]
         │
         ▼
3. STOPWORD REMOVAL
   → ["yellow", "spots", "tomato", "leaves"]
         │
         ▼
4. STEM
   → ["yellow", "spot", "tomato", "leav"]
         │
         ▼
5. QUERY EXPANSION
   → ["yellow", "spot", "tomato", "leav", "yellowing", "spots", "lesion"]
         │
         ▼
6. RETRIEVAL (BM25/TF-IDF/Boolean)
   → Candidate documents from inverted index
         │
         ▼
7. SCORING & RANKING
   → [(doc1, 15.26), (doc2, 8.62), ...]
         │
         ▼
Output: Ranked results with metadata
```

### BM25 Formula
```
Score(Q, D) = Σ IDF(tᵢ) × [tf(tᵢ,D) × (k₁+1)] / [tf(tᵢ,D) + k₁×(1-b+b×|D|/avgdl)]

Where:
  k₁ = 1.5  (term frequency saturation)
  b  = 0.75 (document length normalization)
  IDF(t) = log((N - df + 0.5) / (df + 0.5) + 1)
```

### TF-IDF Formula
```
TF-IDF(t, d) = TF(t, d) × IDF(t)
TF(t, d)    = freq(t, d) / |d|
IDF(t)      = log((N + 1) / (df + 1)) + 1

Cosine Similarity(q, d) = (q · d) / (|q| × |d|)
```

---

## Evaluation Metrics

### How Evaluation Works

KrishiSearch uses **pseudo-relevance feedback**:
1. BM25 top-3 results are treated as the relevant set
2. All three models are then evaluated against this relevant set
3. This enables comparison without manual relevance judgments

### Sample Evaluation Output

```
Query: "yellow spots on tomato leaves"
Relevant Documents: 3

── BM25 ─────────────────────────────
   Precision : 100.00%
   Recall    : 100.00%
   F1-Score  : 100.00%
   Avg Prec  : 100.00%

── TF-IDF ───────────────────────────
   Precision : 66.67%
   Recall    : 66.67%
   F1-Score  : 66.67%
   Avg Prec  : 72.22%

── BOOLEAN ──────────────────────────
   Precision : 33.33%
   Recall    : 33.33%
   F1-Score  : 33.33%
   Avg Prec  : 33.33%
```

---

## Dataset

### Coverage
| Crop | Category | Documents |
|------|----------|-----------|
| Tomato | Vegetable | Early Blight, Late Blight |
| Paddy | Cereal | Blast Disease, Brown Plant Hopper |
| Cotton | Cash Crop | Leaf Curl Virus |
| Wheat | Cereal | Yellow Rust |
| Maize | Cereal | Fall Armyworm |
| Groundnut | Oilseed | Leaf Spot |
| Sugarcane | Cash Crop | Red Rot |
| Banana | Fruit | Panama Wilt |
| Chilli | Vegetable | Anthracnose |
| Soybean | Pulse/Oilseed | Mosaic Virus |
| General | — | Fertilizer, Weather, Market, Schemes |

---

## Research Notes

### Key Findings from Model Comparison

1. **BM25 outperforms TF-IDF** for agricultural queries because:
   - BM25 handles term frequency saturation (a word appearing 10× is not 10× more relevant)
   - BM25 normalizes for document length (longer documents don't unfairly dominate)

2. **Boolean Retrieval is too strict** for natural language queries:
   - "yellow spots tomato" as AND → misses documents with synonyms
   - Falls back to OR automatically for better coverage

3. **Query Expansion improves recall** significantly:
   - "paddy" → adds "rice" → finds documents using either term
   - Critical for agricultural domain with many regional synonyms

4. **Stemming benefits**:
   - "yellowing", "yellowed" → "yellow" → better cross-document matching
   - Reduced index size by ~20%

### Academic Contributions

- **Domain-specific synonym expansion** for Indian agriculture
- **Zero-dependency NLP pipeline** (no NLTK/spaCy required)
- **Side-by-side model comparison** with live evaluation metrics
- **Extensible admin interface** for knowledge base management

---

## Deployment

### Local Development
```bash
python app.py
# Runs at http://localhost:5000 with debug=True
```

### Production (Gunicorn)
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 "app:create_app()"
```

### Docker
```dockerfile
FROM python:3.11-slim
WORKDIR /app
COPY . .
RUN pip install flask gunicorn
EXPOSE 5000
CMD ["gunicorn", "-w", "2", "-b", "0.0.0.0:5000", "app:create_app()"]
```

### Environment Variables
| Variable | Default | Description |
|----------|---------|-------------|
| SECRET_KEY | farmer-ir-secret-2024 | Flask session secret |
| PORT | 5000 | Server port |

---

## Testing

```bash
# Run all 21 unit tests
python tests/test_ir_models.py

# Expected output:
# ✓ test_tokenize
# ✓ test_remove_stopwords
# ... (21 tests)
# Results: 21 passed, 0 failed
```

### Test Coverage
- ✅ NLP Preprocessor (tokenize, stopwords, stemming, expansion, spell-correct)
- ✅ Inverted Index (build, term frequency, doc frequency)
- ✅ BM25 (search, ranking order, IDF scores)
- ✅ TF-IDF (search, cosine similarity)
- ✅ Boolean Retrieval (AND, OR, simple queries)
- ✅ Evaluation Metrics (precision, recall, F1, all models)

---

## Future Work

1. **Semantic Search** — BERT/sentence-transformers dense embeddings
2. **Kannada Language Support** — Multilingual tokenization and document storage
3. **Voice Search** — Web Speech API integration
4. **Real-time Market Prices** — Agmarknet API integration
5. **Image-based Disease Detection** — CNN model for leaf disease from photos
6. **Mobile App** — React Native wrapper for offline use
7. **Federated Search** — Integrate government agricultural databases

---

## References

1. Manning, C. D., Raghavan, P., & Schütze, H. (2008). *Introduction to Information Retrieval.* Cambridge University Press.
2. Robertson, S. E., & Sparck Jones, K. (1976). Relevance weighting of search terms. *JASIS, 27(3)*, 129-146.
3. Salton, G., & McGill, M. J. (1983). *Introduction to Modern Information Retrieval.* McGraw-Hill.
4. Robertson, S., & Zaragoza, H. (2009). The Probabilistic Relevance Framework: BM25 and Beyond. *Foundations and Trends in IR, 3(4)*, 333-389.
5. Baeza-Yates, R., & Ribeiro-Neto, B. (2011). *Modern Information Retrieval.* ACM Press.

---

*Built as an academic IR research project demonstrating real-world information retrieval techniques applied to the Indian agricultural domain.*
