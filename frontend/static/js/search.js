/* ============================================================
   KrishiSearch — Frontend Search Logic
   ============================================================ */

// ── State ────────────────────────────────────────────────────
const state = {
  query: "",
  model: "bm25",
  category: "",
  results: [],
  loading: false,
};

// ── DOM References ───────────────────────────────────────────
const searchInput   = document.getElementById("searchInput");
const searchBtn     = document.getElementById("searchBtn");
const suggestionsEl = document.getElementById("suggestions");
const resultsGrid   = document.getElementById("resultsGrid");
const queryInfoEl   = document.getElementById("queryInfo");
const noResultsEl   = document.getElementById("noResults");
const loadingEl     = document.getElementById("loading");
const filtersBar    = document.getElementById("filtersBar");
const resultCount   = document.getElementById("resultCount");
const historyList   = document.getElementById("historyList");
const statsBar      = document.getElementById("statsBar");

// ── Init ─────────────────────────────────────────────────────
document.addEventListener("DOMContentLoaded", () => {
  loadStats();
  loadHistory();
  setupModelTabs();
  setupCategoryFilters();
  setupSearchInput();
  setupKeyboard();
});

// ── Model Tabs ───────────────────────────────────────────────
function setupModelTabs() {
  document.querySelectorAll(".model-tab").forEach(btn => {
    btn.addEventListener("click", () => {
      document.querySelectorAll(".model-tab").forEach(b => b.classList.remove("active"));
      btn.classList.add("active");
      state.model = btn.dataset.model;
      if (state.query) performSearch();
    });
  });
}

// ── Category Filters ─────────────────────────────────────────
function setupCategoryFilters() {
  document.querySelectorAll(".filter-chip").forEach(chip => {
    chip.addEventListener("click", () => {
      document.querySelectorAll(".filter-chip").forEach(c => c.classList.remove("active"));
      chip.classList.add("active");
      state.category = chip.dataset.cat;
      if (state.query) performSearch();
    });
  });
}

// ── Search Input / Suggestions ───────────────────────────────
function setupSearchInput() {
  let debounceTimer;
  searchInput.addEventListener("input", () => {
    const val = searchInput.value.trim();
    clearTimeout(debounceTimer);
    if (val.length >= 2) {
      debounceTimer = setTimeout(() => fetchSuggestions(val), 250);
    } else {
      hideSuggestions();
    }
  });

  searchInput.addEventListener("focus", () => {
    if (searchInput.value.trim().length >= 2) fetchSuggestions(searchInput.value.trim());
  });

  searchBtn.addEventListener("click", () => {
    state.query = searchInput.value.trim();
    if (state.query) { hideSuggestions(); performSearch(); }
  });
}

function setupKeyboard() {
  searchInput.addEventListener("keydown", e => {
    if (e.key === "Enter") {
      state.query = searchInput.value.trim();
      if (state.query) { hideSuggestions(); performSearch(); }
    }
    if (e.key === "Escape") hideSuggestions();
  });
  document.addEventListener("click", e => {
    if (!e.target.closest(".search-container")) hideSuggestions();
  });
}

// ── Suggestions ──────────────────────────────────────────────
async function fetchSuggestions(prefix) {
  try {
    const res = await fetch(`/api/suggest?q=${encodeURIComponent(prefix)}`);
    const data = await res.json();
    renderSuggestions(data);
  } catch (err) {
    hideSuggestions();
  }
}

function renderSuggestions(items) {
  if (!items.length) { hideSuggestions(); return; }
  suggestionsEl.innerHTML = items.map(s =>
    `<div class="suggestion-item" onclick="setQuery('${escHtml(s)}')">${escHtml(s)}</div>`
  ).join("");
  suggestionsEl.style.display = "block";
}

function hideSuggestions() {
  suggestionsEl.style.display = "none";
  suggestionsEl.innerHTML = "";
}

// ── Perform Search ───────────────────────────────────────────
async function performSearch() {
  if (!state.query || state.loading) return;
  state.loading = true;
  showLoading(true);
  clearResults();
  filtersBar.style.display = "block";

  const params = new URLSearchParams({
    q: state.query,
    model: state.model,
    top_k: 12,
    ...(state.category ? { category: state.category } : {}),
  });

  try {
    const res = await fetch(`/api/search?${params}`);
    const data = await res.json();

    if (data.error) {
      showError(data.error);
      return;
    }

    state.results = data.results || [];
    renderQueryInfo(data);
    renderResults(state.results);
    resultCount.textContent = `${data.total} result${data.total !== 1 ? "s" : ""}`;
    loadHistory();
  } catch (err) {
    showError("Search failed. Please try again.");
  } finally {
    state.loading = false;
    showLoading(false);
  }
}

// ── Render Query Info ─────────────────────────────────────────
function renderQueryInfo(data) {
  let html = `<div class="qi-row">
    <span class="qi-label">Query:</span>
    <span class="qi-val">"${escHtml(data.query)}"</span>`;

  if (data.corrected_query && data.corrected_query !== data.query) {
    html += `<span class="qi-corrected"> → corrected to "${escHtml(data.corrected_query)}"</span>`;
  }
  html += `</div>`;

  if (data.tokens && data.tokens.length) {
    html += `<div class="qi-row">
      <span class="qi-label">Tokens:</span>
      <span class="qi-val">${data.tokens.map(t => `<span class="qi-tag">${escHtml(t)}</span>`).join("")}</span>
    </div>`;
  }

  if (data.expanded_tokens && data.expanded_tokens.length > data.tokens.length) {
    const extra = data.expanded_tokens.filter(t => !data.tokens.includes(t));
    if (extra.length) {
      html += `<div class="qi-row">
        <span class="qi-label">Expanded:</span>
        <span class="qi-val">${extra.map(t => `<span class="qi-tag" style="background:#4A90D9">${escHtml(t)}</span>`).join("")}</span>
      </div>`;
    }
  }

  html += `<div class="qi-row">
    <span class="qi-label">Model:</span>
    <span class="qi-val" style="font-family:var(--mono);color:var(--leaf)">${data.model.toUpperCase()}</span>
  </div>`;

  queryInfoEl.innerHTML = html;
  queryInfoEl.style.display = "block";
}

// ── Render Results ───────────────────────────────────────────
function renderResults(results) {
  if (!results.length) {
    noResultsEl.style.display = "block";
    return;
  }
  noResultsEl.style.display = "none";

  resultsGrid.innerHTML = results.map((doc, i) => {
    const snippet = doc.symptoms || doc.treatment || doc.fertilizer || doc.weather_advisory || "";
    const tags = buildTags(doc);
    const delay = `${i * 0.05}s`;
    const scorePct = Math.min(100, Math.round((doc.score || 0) * 200));

    return `
    <div class="result-card" style="animation-delay:${delay}"
         onclick="openModal(${doc.id})">
      <div class="card-header">
        <span class="card-crop">${escHtml(doc.crop)}</span>
        <span class="card-category">${escHtml(doc.category || "")}</span>
      </div>
      <div class="card-title">${escHtml(doc.disease && doc.disease !== "N/A" ? doc.disease : doc.crop)}</div>
      <div class="card-snippet">${escHtml(snippet.slice(0, 200))}</div>
      <div class="card-footer">
        <div class="card-score">
          <div class="score-bar"><div class="score-fill" style="width:${scorePct}%"></div></div>
          <span class="score-label">${doc.relevance_pct || scorePct}%</span>
        </div>
        <div class="card-tags">${tags}</div>
      </div>
    </div>`;
  }).join("");
}

function buildTags(doc) {
  const tags = [];
  if (doc.disease && doc.disease !== "N/A") tags.push(`<span class="card-tag disease">🦠 ${escHtml(doc.disease.slice(0,20))}</span>`);
  if (doc.market_price && doc.market_price !== "N/A") tags.push(`<span class="card-tag market">💰 Price</span>`);
  if (doc.weather_advisory && doc.weather_advisory !== "N/A") tags.push(`<span class="card-tag weather">🌦 Weather</span>`);
  if (doc.government_scheme && doc.government_scheme !== "N/A") tags.push(`<span class="card-tag">📋 Scheme</span>`);
  return tags.slice(0, 3).join("");
}

// ── Modal ─────────────────────────────────────────────────────
async function openModal(docId) {
  try {
    const res = await fetch(`/api/document/${docId}`);
    const doc = await res.json();
    renderModal(doc);
  } catch {
    const doc = state.results.find(r => r.id === docId);
    if (doc) renderModal(doc);
  }
}

function renderModal(doc) {
  const sections = [
    { key: "symptoms",          label: "🔴 Symptoms" },
    { key: "causes",            label: "⚠️ Causes" },
    { key: "treatment",         label: "💊 Treatment" },
    { key: "prevention",        label: "🛡 Prevention" },
    { key: "fertilizer",        label: "🌱 Fertilizer" },
    { key: "weather_advisory",  label: "🌦 Weather Advisory" },
    { key: "market_price",      label: "💰 Market Price" },
    { key: "government_scheme", label: "📋 Government Schemes" },
  ];

  const validSections = sections.filter(s => doc[s.key] && doc[s.key] !== "N/A");

  const content = `
    <span class="modal-crop-badge">${escHtml(doc.crop)} · ${escHtml(doc.category || "")}</span>
    <div class="modal-title">${escHtml(doc.disease && doc.disease !== "N/A" ? doc.disease : doc.crop)}</div>
    <div class="modal-category">${doc.region ? `📍 ${escHtml(doc.region)}` : ""} ${doc.season ? `· 🗓 ${escHtml(doc.season)}` : ""}</div>
    <div class="modal-grid">
      ${validSections.map(s => `
        <div class="modal-section">
          <div class="modal-section-title">${s.label}</div>
          <div class="modal-section-body">${escHtml(doc[s.key])}</div>
        </div>
      `).join("")}
    </div>
  `;

  document.getElementById("modalContent").innerHTML = content;
  document.getElementById("modalOverlay").classList.add("open");
}

function closeModal() {
  document.getElementById("modalOverlay").classList.remove("open");
}

// ── History ──────────────────────────────────────────────────
async function loadHistory() {
  try {
    const res = await fetch("/api/history");
    const data = await res.json();
    if (!data.length) {
      historyList.innerHTML = `<div style="padding:12px;color:var(--muted);font-size:0.82rem;text-align:center">No searches yet</div>`;
      return;
    }
    historyList.innerHTML = data.map(h => `
      <div class="history-item" onclick="setQuery('${escHtml(h.query)}');performSearch()">
        <div class="hi-query">${escHtml(h.query)}</div>
        <div class="hi-meta">${h.model_used.toUpperCase()} · ${h.results_count} results</div>
      </div>
    `).join("");
  } catch {
    historyList.innerHTML = "";
  }
}

// ── Stats ────────────────────────────────────────────────────
async function loadStats() {
  try {
    const res = await fetch("/api/stats");
    const s = await res.json();
    statsBar.innerHTML = `
      <span>📚 Documents: <span class="stats-val">${s.total_documents}</span></span>
      <span>🔤 Terms: <span class="stats-val">${s.unique_terms}</span></span>
      <span>📏 Avg length: <span class="stats-val">${s.avg_doc_length}</span></span>
      <span>⚙️ Engine: <span class="stats-val">BM25 + TF-IDF + Boolean</span></span>
    `;
  } catch {
    statsBar.innerHTML = `<span>KrishiSearch IR Engine</span>`;
  }
}

// ── Utility ───────────────────────────────────────────────────
function setQuery(q) {
  searchInput.value = q;
  state.query = q;
  hideSuggestions();
  performSearch();
}

function showLoading(show) {
  loadingEl.style.display = show ? "block" : "none";
}

function clearResults() {
  resultsGrid.innerHTML = "";
  queryInfoEl.style.display = "none";
  noResultsEl.style.display = "none";
}

function showError(msg) {
  resultsGrid.innerHTML = `<div style="padding:40px;color:var(--muted);text-align:center">${escHtml(msg)}</div>`;
}

function escHtml(str) {
  if (!str) return "";
  return String(str)
    .replace(/&/g, "&amp;").replace(/</g, "&lt;")
    .replace(/>/g, "&gt;").replace(/"/g, "&quot;");
}

// Expose globally
window.setQuery = setQuery;
window.performSearch = performSearch;
window.openModal = openModal;
window.closeModal = closeModal;
window.loadHistory = loadHistory;
