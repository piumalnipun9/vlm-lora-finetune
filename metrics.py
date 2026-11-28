"""Evaluation metrics for object descriptions (pure Python, no Java needed).

* object hit rate : does the output name the right LVIS category?
* name extraction : short descriptive name from a description (for scene graphs)
* CIDEr / BLEU-4 / ROUGE-L against the reference description
* everything is also reported per size bucket (small / medium / large)
"""
from __future__ import annotations

import re
from collections import defaultdict

_ARTICLES = re.compile(r"^(a|an|the|this|that|one|two|some|several)\s+", re.I)
# a description's opening noun phrase usually ends at one of these
_NAME_STOP = re.compile(
    r"\s+(with|featuring|that|which|who|wearing|holding|having|in|on|at|of|"
    r"is|are|has|have|appears|showing|displaying|made|covered|positioned|placed|"
    r"features|feature|consists|sits|stands|sitting|standing|lying|hanging|resting|"
    r"and|against|under|over|near|for|from)\s+|[.;:(]", re.I)


def normalize(text: str) -> str:
    text = text.lower().replace("_", " ")
    text = re.sub(r"[^a-z0-9' ]+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


_QUANTITY_OF = re.compile(
    r"\b(piece|pieces|slice|slices|roll|bunch|pair|stack|pile|cluster|loaf|sheet|"
    r"strip|chunk|group|set|head|stalk|sprig|wedge|portion|serving)\s+of\s+", re.I)


def extract_name(description: str, max_words: int = 6) -> str:
    """'A Siemens microwave oven with a stainless...' -> 'siemens microwave oven'.
    'A piece of broccoli with ...' -> 'piece of broccoli'."""
    first = description.strip().split("\n")[0]
    first = _QUANTITY_OF.sub(lambda m: f"{m.group(1)}_of_", first)  # keep 'piece of X' together
    head = _NAME_STOP.split(first, maxsplit=1)[0]
    head = _ARTICLES.sub("", head.strip())
    words = normalize(head).split()
    return " ".join(words[-max_words:]) if words else ""


def category_terms(category: str) -> list[str]:
    """LVIS name -> phrases that count as naming it.
    'glass (drink container)' -> ['glass'];  'tennis racket' -> ['tennis racket', 'racket']"""
    base = normalize(re.sub(r"\(.*?\)", "", category))
    terms = {base}
    if " " in base:
        terms.add(base.split()[-1])  # head noun
    return sorted(t for t in terms if t)


def _plural_pattern(term: str) -> str:
    w = re.escape(term)
    return rf"\b{w}(s|es)?\b" if not term.endswith("s") else rf"\b{w}\b"


def category_hit(prediction: str, category: str) -> bool:
    pred = normalize(prediction)
    return any(re.search(_plural_pattern(t), pred) for t in category_terms(category))


# --------------------------------------------------------------------------
# n-gram metrics (CIDEr-D, BLEU-4, ROUGE-L) on pre-tokenised text
# --------------------------------------------------------------------------
def _scores(refs: dict, hyps: dict) -> dict:
    from pycocoevalcap.bleu.bleu import Bleu
    from pycocoevalcap.cider.cider import Cider
    from pycocoevalcap.rouge.rouge import Rouge
    out = {}
    out["CIDEr"], _ = Cider().compute_score(refs, hyps)
    bleu, _ = Bleu(4).compute_score(refs, hyps, verbose=0)
    out["BLEU4"] = bleu[3]
    out["ROUGE_L"], _ = Rouge().compute_score(refs, hyps)
    return {k: float(v) for k, v in out.items()}


def evaluate_predictions(rows: list[dict]) -> dict:
    """rows: dicts with prediction, caption, category, size_bucket."""
    def summarize(subset: list[dict]) -> dict:
        if not subset:
            return {}
        refs = {i: [normalize(r["caption"]) or "empty"] for i, r in enumerate(subset)}
        hyps = {i: [normalize(r["prediction"]) or "empty"] for i, r in enumerate(subset)}
        res = {
            "n": len(subset),
            "hit_rate": sum(category_hit(r["prediction"], r["category"]) for r in subset) / len(subset),
            "name_hit_rate": sum(category_hit(extract_name(r["prediction"]), r["category"])
                                 for r in subset) / len(subset),
            "empty_rate": sum(not r["prediction"].strip() for r in subset) / len(subset),
            "mean_words": sum(len(r["prediction"].split()) for r in subset) / len(subset),
        }
        try:
            res.update(_scores(refs, hyps))
        except ImportError:
            print("pycocoevalcap not installed: skipping CIDEr/BLEU/ROUGE")
        return res

    by_bucket = defaultdict(list)
    for r in rows:
        by_bucket[r["size_bucket"]].append(r)
    return {"all": summarize(rows),
            **{b: summarize(by_bucket[b]) for b in ("small", "medium", "large") if b in by_bucket}}
