"""Search over the knowledge base, built for mixed Egyptian Arabic and English.

It is TF-IDF with cosine similarity, written in plain Python so the app stays small
and starts quickly on a serverless host.

The default compares short letter sequences, so words still match when their prefixes
or endings differ. Matching whole words, and combining both, are kept so that
evals/run_retrieval.py can compare them. Neither did better on our questions.
"""
import json
import math
import re
from collections import Counter, defaultdict
from collections.abc import Callable
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data" / "knowledge.json"

_DIACRITICS = re.compile(r"[\u064B-\u0652\u0670\u0640]")
_LETTERS = str.maketrans({"أ": "ا", "إ": "ا", "آ": "ا", "ى": "ي", "ة": "ه", "ؤ": "و", "ئ": "ي"})
_DIGITS = str.maketrans("٠١٢٣٤٥٦٧٨٩", "0123456789")
_PREFIXES = ("وال", "بال", "لل", "ال")
_STOPWORDS = set(
    "the a an is are do does i you it to of in on for and or can my me we what how if at with be there "
    "في من علي ايه هو هي انا عايز عاوز عندكم عندكو ممكن لو و يا مع اللي ده دي كام بكام هل ازاي".split()
)


def normalize(text: str) -> str:
    """Lowercase, unify Arabic letter variants and digits, drop punctuation."""
    text = _DIACRITICS.sub("", text.lower()).translate(_LETTERS).translate(_DIGITS)
    text = re.sub(r"(?<=\d),(?=\d)", "", text)  # 2,400 -> 2400
    return re.sub(r"[^\w\s]", " ", text)


def words(text: str) -> list[str]:
    """Whole words, without common Arabic prefixes and very common words."""
    found = []
    for word in normalize(text).split():
        for prefix in _PREFIXES:
            if word.startswith(prefix) and len(word) - len(prefix) >= 3:
                word = word[len(prefix):]
                break
        if word not in _STOPWORDS:
            found.append(word)
    return found


def letter_sequences(text: str) -> list[str]:
    """Every run of 3 to 5 letters inside each word. Spaces mark where words start and end."""
    found = []
    for word in normalize(text).split():
        padded = f" {word} "
        for size in (3, 4, 5):
            if len(padded) <= size:
                found.append(padded)
                break
            found += [padded[i : i + size] for i in range(len(padded) - size + 1)]
    return found


class TfidfIndex:
    """Rare terms count for more. Each text becomes a vector of length 1, so the dot product is the similarity."""

    def __init__(self, texts: list[str], analyze: Callable[[str], list[str]]):
        self._analyze = analyze
        counts = [Counter(analyze(text)) for text in texts]
        in_texts = Counter(term for count in counts for term in count)
        self._idf = {term: math.log((1 + len(texts)) / (1 + n)) + 1 for term, n in in_texts.items()}
        self._size = len(texts)
        self._postings: dict[str, list[tuple[int, float]]] = defaultdict(list)
        for i, count in enumerate(counts):
            for term, weight in self._vector(count).items():
                self._postings[term].append((i, weight))

    def _vector(self, counts: Counter) -> dict[str, float]:
        weights = {t: (1 + math.log(n)) * self._idf[t] for t, n in counts.items() if t in self._idf}
        length = math.sqrt(sum(w * w for w in weights.values())) or 1.0
        return {t: w / length for t, w in weights.items()}

    def scores(self, query: str) -> list[float]:
        result = [0.0] * self._size
        for term, weight in self._vector(Counter(self._analyze(query))).items():
            for i, doc_weight in self._postings[term]:
                result[i] += weight * doc_weight
        return result


class KnowledgeBase:
    def __init__(self, path: Path = DATA, min_score: float = 0.06):
        self.docs = json.loads(path.read_text(encoding="utf-8"))
        self.min_score = min_score
        # Titles are repeated so that they count for more than body text.
        texts = [" ".join([d["title_en"], d["title_ar"]] * 2 + [d["text_en"], d["text_ar"]]) for d in self.docs]
        self._words = TfidfIndex(texts, words)
        self._letters = TfidfIndex(texts, letter_sequences)

    def search(self, query: str, k: int = 3, mode: str = "letters") -> list[dict]:
        """Return up to k documents, best first. mode is 'letters', 'words' or 'combined'."""
        if mode == "letters":
            scores = self._letters.scores(query)
        elif mode == "words":
            scores = self._words.scores(query)
        else:
            pairs = zip(self._letters.scores(query), self._words.scores(query), strict=True)
            scores = [(a + b) / 2 for a, b in pairs]
        best = sorted(range(len(scores)), key=lambda i: -scores[i])[:k]
        return [{**self.docs[i], "score": round(scores[i], 3)} for i in best if scores[i] >= self.min_score]
