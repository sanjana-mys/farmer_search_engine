"""
NLP Preprocessing Pipeline
Implements: Tokenization, Stopword Removal, Stemming/Lemmatization, Spell Correction
"""
import re
import string
from collections import Counter

# ── Minimal built-in stemmers / stop words so no NLTK download is required ────
STOP_WORDS = {
    "a","an","the","and","or","but","is","are","was","were","be","been","being",
    "have","has","had","do","does","did","will","would","could","should","may",
    "might","shall","can","to","of","in","on","at","by","for","with","about",
    "as","it","its","this","that","these","those","i","we","you","he","she",
    "they","me","him","her","us","them","what","which","who","how","when",
    "where","why","not","no","nor","so","yet","both","either","neither",
    "each","few","more","most","other","some","such","than","then","there",
    "from","into","through","during","before","after","above","below","between",
    "out","off","over","under","again","further","here","once","any","all",
    "my","our","your","their"
}

# Simple suffix-stripping stemmer (Porter-like rules, no external deps)
SUFFIXES = [
    ("ational","ate"),("tional","tion"),("enci","ence"),("anci","ance"),
    ("izer","ize"),("ising","ise"),("izing","ize"),("ising","ise"),
    ("ising","ise"),("ation","ate"),("ator","ate"),("alism","al"),
    ("ness",""),("ment",""),("ful",""),("ous",""),("ive",""),
    ("ies","y"),("ied","y"),("ing",""),("ings",""),("edly",""),
    ("edly",""),("ed",""),("isation","ise"),
    ("ings","ing"),("ingly",""),
    ("s",""),("es",""),
]

AGRICULTURAL_SYNONYMS = {
    "paddy": ["rice","dhaan"],
    "rice": ["paddy","dhaan"],
    "maize": ["corn","makka"],
    "corn": ["maize","makka"],
    "groundnut": ["peanut","moongphali"],
    "peanut": ["groundnut","moongphali"],
    "yellow": ["yellowing","yellowish","pale"],
    "spot": ["spots","lesion","lesions","patch","patches"],
    "blight": ["disease","infection","rot"],
    "wilt": ["wilting","wilted","collapse"],
    "pest": ["insect","bug","infestation","attack"],
    "treatment": ["cure","remedy","control","management"],
    "fertilizer": ["nutrient","manure","compost","fertiliser"],
    "weather": ["climate","forecast","rain","temperature"],
    "market": ["mandi","apmc","price","rate"],
    "government": ["scheme","yojana","program","subsidy"],
    "spray": ["spraying","application","apply"],
    "leaf": ["leaves","foliage"],
    "fungal": ["fungus","fungi"],
    "disease": ["infection","blight","rot","wilt","virus"],
}


def tokenize(text: str) -> list:
    """Basic whitespace + punctuation tokenizer."""
    text = text.lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    tokens = text.split()
    return tokens


def remove_stopwords(tokens: list) -> list:
    return [t for t in tokens if t not in STOP_WORDS and len(t) > 1]


def simple_stem(word: str) -> str:
    """Lightweight suffix stripping."""
    if len(word) < 4:
        return word
    for suffix, replacement in SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: len(word) - len(suffix)] + replacement
    return word


def stem_tokens(tokens: list) -> list:
    return [simple_stem(t) for t in tokens]


def expand_query(tokens: list) -> list:
    """Add synonyms for known agricultural terms."""
    expanded = list(tokens)
    for token in tokens:
        synonyms = AGRICULTURAL_SYNONYMS.get(token, [])
        for syn in synonyms:
            if syn not in expanded:
                expanded.append(syn)
    return expanded


def spell_correct(query: str, vocabulary: set) -> str:
    """Simple edit-distance-1 spell corrector."""
    words = query.lower().split()
    corrected = []
    for word in words:
        if word in vocabulary or len(word) <= 2:
            corrected.append(word)
        else:
            candidates = _edits1(word) & vocabulary
            if candidates:
                corrected.append(max(candidates, key=lambda w: len(w)))
            else:
                corrected.append(word)
    return " ".join(corrected)


def _edits1(word: str) -> set:
    letters = "abcdefghijklmnopqrstuvwxyz"
    splits = [(word[:i], word[i:]) for i in range(len(word) + 1)]
    deletes = [L + R[1:] for L, R in splits if R]
    transposes = [L + R[1] + R[0] + R[2:] for L, R in splits if len(R) > 1]
    replaces = [L + c + R[1:] for L, R in splits if R for c in letters]
    inserts = [L + c + R for L, R in splits for c in letters]
    return set(deletes + transposes + replaces + inserts)


class Preprocessor:
    def __init__(self):
        self.vocabulary = set()

    def build_vocabulary(self, documents: list):
        for doc in documents:
            tokens = tokenize(doc)
            tokens = remove_stopwords(tokens)
            tokens = stem_tokens(tokens)
            self.vocabulary.update(tokens)

    def preprocess(self, text: str, expand: bool = False) -> list:
        tokens = tokenize(text)
        tokens = remove_stopwords(tokens)
        tokens = stem_tokens(tokens)
        if expand:
            tokens = expand_query(tokens)
        return tokens

    def preprocess_query(self, query: str, spell_check: bool = True) -> dict:
        original = query.strip()
        if spell_check and self.vocabulary:
            corrected = spell_correct(original, self.vocabulary)
        else:
            corrected = original

        raw_tokens = tokenize(corrected)
        filtered = remove_stopwords(raw_tokens)
        stemmed = stem_tokens(filtered)
        expanded = expand_query(stemmed)

        return {
            "original": original,
            "corrected": corrected,
            "tokens": filtered,
            "stemmed": stemmed,
            "expanded": expanded,
        }
