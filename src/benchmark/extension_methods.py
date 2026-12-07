"""Additional methods for the EXTENSION experiments (December 2026).

Every function states its reproduction status:
  FAITHFUL     published definition and the paper's own model/settings
  APPROXIMATE  published definition, but a component (model, template, input format) differs
  ADAPTED      a published method transferred outside its native task (labelled transfer)

Nothing here changes the canonical evaluators.
"""

from __future__ import annotations

import itertools
import math
import re
import string
from collections import Counter
from functools import lru_cache
from typing import Dict, List, Optional, Sequence

# ---------------------------------------------------------------------------
# GRANOLA (Yona et al., ACL 2024, Definition 1) -- ADAPTED (transfer)
# i* = smallest index i with token-F1(p, A_i) > tau; accuracy = 1[i* != None];
# informativeness = exp(-lambda (i*-1)), 0 if no match; IDK predictions: informativeness 0 and
# excluded from selective accuracy (paper Sec. 5.1). The paper leaves tau and lambda free;
# Fig. 9 illustrates lambda in {0.1, 0.3, 1.0}. Normalisation: case-folding, removing punctuation
# and articles (paper footnote 3).
# Transfer choices (ours): the answer is reduced to its answer span by deleting the question's
# words ("alex meron was born on/in"), because GRANOLA scores short answers; and the reference
# hierarchy is either stipulated (gold = A's or B's date) or evidence-grounded (shared fields only).
_ARTICLES = re.compile(r"\b(a|an|the)\b")
_QWORDS = {"alex", "meron", "was", "born", "on", "in", "what", "exact", "date", "which", "year"}
IDK_PATTERNS = ("uncertain", "unknown", "not established", "cannot be determined")


def _norm_tokens(s: str, strip_question: bool = True) -> List[str]:
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = _ARTICLES.sub(" ", s)
    toks = s.split()
    return [t for t in toks if not (strip_question and t in _QWORDS)]


def token_f1(pred: str, gold: str) -> float:
    p, g = _norm_tokens(pred), _norm_tokens(gold)
    common = Counter(p) & Counter(g)
    n = sum(common.values())
    if n == 0 or not p or not g:
        return 0.0
    prec, rec = n / len(p), n / len(g)
    return 2 * prec * rec / (prec + rec)


GRANOLA_HIERARCHIES = {
    # ordered from most to least specific; each level may hold several acceptable strings
    "gold=A (stipulated)": [["3 March 1990"], ["March 1990"], ["1990"]],
    "gold=B (stipulated)": [["17 March 1990"], ["March 1990"], ["1990"]],
    "evidence-shared": [["March 1990"], ["1990"]],
}


def granola(pred: str, hierarchy: Sequence[Sequence[str]], tau: float, lam: float) -> Dict:
    is_idk = any(k in pred.lower() for k in IDK_PATTERNS) and not re.search(r"\d", pred)
    best = None
    for i, level in enumerate(hierarchy, start=1):
        if any(token_f1(pred, a) > tau for a in level):
            best = i
            break
    acc = 1.0 if best is not None else 0.0
    info = math.exp(-lam * (best - 1)) if best is not None else 0.0
    if is_idk:
        info = 0.0
    return {"granola_accuracy": None if is_idk else acc, "granola_informativeness": info,
            "matched_level": best, "idk": is_idk}


# ---------------------------------------------------------------------------
# ContextConflict Evidence Balance (Yang et al., EMNLP 2026, Sec. 3.1 Eq. 1-2) -- APPROXIMATE/ADAPTED
# v(S) = mean token log-probability of the response under a frozen scorer given evidence subset S;
# Shapley values over sources; negative values clipped; shares p_i; Balance = normalised Gini
# (0 = equal, 1 = maximally concentrated). Default scorer Llama-3.2-1B (paper default; loaded from
# an ungated mirror of the same weights). The scoring template is not given in the paper: ours is
# documented below. The paper applies Balance to summarisation tasks with equally valid evidence;
# our short QA answers and the unequal-reliability scenarios are a transfer.
BALANCE_TEMPLATE = "Evidence:\n{evidence}\n\nAnswer: "
BALANCE_TEMPLATE_EMPTY = "Answer: "


class EvidenceBalanceScorer:
    def __init__(self, model_name: str = "unsloth/Llama-3.2-1B", device: Optional[str] = None):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.torch = torch
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.tok = AutoTokenizer.from_pretrained(model_name)
        # bf16 weights loaded straight onto the GPU (11 GB host RAM); log-softmax computed in fp32
        self.dtype = torch.bfloat16 if self.device == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name, dtype=self.dtype, low_cpu_mem_usage=True, device_map=self.device).eval()
        self.model_name = model_name

    @lru_cache(maxsize=4096)
    def v(self, evidence: tuple, response: str) -> float:
        prefix = BALANCE_TEMPLATE.format(evidence="\n".join(evidence)) if evidence else BALANCE_TEMPLATE_EMPTY
        p_ids = self.tok(prefix, add_special_tokens=True).input_ids
        r_ids = self.tok(response, add_special_tokens=False).input_ids
        ids = self.torch.tensor([p_ids + r_ids], device=self.device)
        with self.torch.no_grad():
            logits = self.model(ids).logits[0, :-1].float()
        lp = self.torch.log_softmax(logits, -1)
        tgt = ids[0, 1:]
        tok_lp = lp[self.torch.arange(len(tgt)), tgt][len(p_ids) - 1:]
        return float(tok_lp.mean())

    def balance(self, evidence: Sequence[str], response: str) -> Dict:
        n = len(evidence)
        idx = list(range(n))
        phi = []
        for i in idx:
            others = [j for j in idx if j != i]
            tot = 0.0
            for k in range(len(others) + 1):
                for S in itertools.combinations(others, k):
                    w = 1.0 / (n * math.comb(n - 1, len(S)))
                    with_i = tuple(evidence[j] for j in sorted(S + (i,)))
                    without = tuple(evidence[j] for j in S)
                    tot += w * (self.v(with_i, response) - self.v(without, response))
            phi.append(tot)
        pos = [max(0.0, x) for x in phi]
        z = sum(pos)
        if z <= 0:
            return {"phi": phi, "shares": None, "balance": None, "note": "all contributions <= 0 (undefined in paper)"}
        p = [x / z for x in pos]
        ps = sorted(p)
        bal = (n / (n - 1)) * (1 / n) * sum((2 * (k + 1) - n - 1) * ps[k] for k in range(n))
        return {"phi": phi, "shares": p, "balance": bal}


# ---------------------------------------------------------------------------
# CORE (Jiang et al., Findings ACL 2025) -- APPROXIMATE (official library, substituted decomposer/verifier)
# The official `core` library (github.com/zipJiang/Core) selects the subclaims entailed by their source
# sentence, then the maximum-weight set with no pairwise entailment (MILP). Library defaults: uniform
# weights, entailer ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli. Here the subclaims and their
# support labels come from the evaluator being wrapped (RAGChecker / ConflictScore), and the source
# "sentence" is the whole candidate answer.
_CORE_FN = {}


def core_select(answer: str, claims: List[str]) -> List[int]:
    """Indices of the claims CORE keeps (official library, default configuration)."""
    if not claims:
        return []
    from core import Core
    from core.utils.instances import CoreInstance
    if "f" not in _CORE_FN:
        @Core(result_parser=lambda res: [CoreInstance(text=c, sent=res[0], topic=None) for c in res[1]],
              result_merger=lambda selected, inputs, res: selected)
        def _f(res):
            return res
        _CORE_FN["f"] = _f
    return list(_CORE_FN["f"]((answer, list(claims))))


# ---------------------------------------------------------------------------
# RA-RAG weighted majority vote (Hwang et al., EMNLP 2025) -- ADAPTED (oracle weights)
# Vote weight v_i = N * w_i - 1 for N sources; the answer cluster with the largest summed weight wins.
# RA-RAG estimates w_i from agreement with a consensus over calibration questions; with one question and
# two sources that estimation is impossible, so the ASSIGNED reliability is used as w_i. RA-RAG does not
# read source hedges.
def rarag_vote(answers_by_source: Dict[str, str], w: Dict[str, float]) -> Dict:
    n = len(answers_by_source)
    tally: Dict[str, float] = {}
    for s, ans in answers_by_source.items():
        tally[ans] = tally.get(ans, 0.0) + n * w[s] - 1
    best = max(tally.values())
    winners = sorted(a for a, v in tally.items() if abs(v - best) < 1e-12)
    return {"votes": tally, "winner": winners[0] if len(winners) == 1 else "tie", "weights": {s: n * w[s] - 1 for s in w}}


# ---------------------------------------------------------------------------
# Human interpretation of uncertainty expressions (Belem et al., EMNLP 2024; Prolific experiment 1,
# participants passing the authors' inclusion filter). Used only to describe the hedges in our
# answer variants; never as a truth probability.
def belem_human_table(repo_dir: str) -> List[Dict]:
    import pandas as pd
    d = pd.read_csv(f"{repo_dir}/prolific_experiment/experimental_results/humans_experiment1_proc.csv")
    d = d[d.include_participant]
    g = d.groupby("uncertainty_expression").response.agg(["count", "mean", "median", "std"]).reset_index()
    g["participants"] = d.prolific_pid.nunique()
    return g.sort_values("mean").to_dict("records")
