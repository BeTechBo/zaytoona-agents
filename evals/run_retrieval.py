"""How often does search find the right page? Needs no API key.

Usage: python -m evals.run_retrieval
"""
import json
from pathlib import Path

from app.retrieval import KnowledgeBase

CASES = json.loads((Path(__file__).parent / "retrieval_cases.json").read_text(encoding="utf-8"))


def score(kb: KnowledgeBase, mode: str, cases: list[dict]) -> tuple[int, int]:
    """Count the questions whose right page came first, and whose right page was in the top three."""
    first = top3 = 0
    for case in cases:
        ids = [hit["id"] for hit in kb.search(case["q"], k=3, mode=mode)]
        first += ids[:1] == [case["expect"]]
        top3 += case["expect"] in ids
    return first, top3


if __name__ == "__main__":
    kb = KnowledgeBase()
    for name, cases in {
        "all": CASES,
        "Arabic": [c for c in CASES if c["lang"] == "ar"],
        "English": [c for c in CASES if c["lang"] == "en"],
    }.items():
        print(f"\n{name} ({len(cases)} questions)")
        for mode in ("words", "combined", "letters"):
            first, top3 = score(kb, mode, cases)
            print(f"  {mode:<9} first: {first / len(cases):6.1%}   top 3: {top3 / len(cases):6.1%}")
    print("\nMissed in the top 3 (letters, the default):")
    for case in CASES:
        ids = [hit["id"] for hit in kb.search(case["q"])]
        if case["expect"] not in ids:
            print(f"  {case['q']}  expected {case['expect']}, got {ids}")
