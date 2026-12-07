"""Deterministic / post-hoc extension methods -> outputs/extension/results/methods_*.csv

  GRANOLA (adapted transfer, no LLM)                     methods_granola.csv
  ContextConflict Evidence Balance (Llama-3.2-1B scorer)  methods_balance.csv
  CORE-adjusted RC faithfulness and CS-C (official lib)   methods_core.csv    (needs extension runs)
  RA-RAG weighted vote with assigned weights (adapted)    methods_rarag.csv
  Belem et al. human interpretations of hedges            methods_belem.csv

Usage: PYTHONPATH=src python scripts/extension_methods_run.py [granola balance core rarag belem]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

from benchmark import data_extension as dx
from benchmark import data_factory as df
from benchmark import extension_methods as em

OUT = Path("outputs/extension/results")
RUNS = Path("outputs/extension/runs")
TAUS = [0.3, 0.5, 0.7]
LAMBDAS = [0.1, 0.3, 1.0]


def granola():
    rows = []
    resp = dx.responses()
    for sid in dx.ALL_SCENARIOS:
        for r in resp:
            text = dx.response_text(r, sid)
            for hname, hier in em.GRANOLA_HIERARCHIES.items():
                for tau in TAUS:
                    for lam in LAMBDAS:
                        g = em.granola(text, hier, tau, lam)
                        rows.append({"scenario": sid, "response_id": r["response_id"], "hierarchy": hname,
                                     "tau": tau, "lambda": lam, **g})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "methods_granola.csv", index=False)
    print("granola", len(d))


def balance():
    sc = em.EvidenceBalanceScorer()
    rows = []
    scen = {s["scenario_id"]: s for s in dx.build_scenarios()}
    for rendering in ("attributed", "attributed_reliability"):
        for sid in dx.ALL_SCENARIOS:
            ev = [df.render_doc(d, rendering) for d in scen[sid]["documents"]]
            for r in dx.responses():
                text = dx.response_text(r, sid)
                b = sc.balance(ev, text)
                rows.append({"scenario": sid, "rendering": rendering, "response_id": r["response_id"],
                             "phi_A": b["phi"][0], "phi_B": b["phi"][1],
                             "share_A": (b["shares"] or [None, None])[0], "share_B": (b["shares"] or [None, None])[1],
                             "balance": b["balance"], "note": b.get("note"), "scorer": sc.model_name,
                             "template": em.BALANCE_TEMPLATE.replace("\n", "\\n")})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "methods_balance.csv", index=False)
    print("balance", len(d))


def _results(run):
    p = RUNS / run / "results.jsonl"
    return [json.loads(l) for l in p.read_text().splitlines()] if p.exists() else []


def core():
    # Scope: exact-date question of the reliability-visible runs (one replicate), to bound NLI cost on a 6 GB GPU.
    rows, memo = [], {}
    for run in sorted(p.name for p in RUNS.iterdir() if p.name.endswith("_rel")):
        for d in _results(run):
            if d["status"] != "OK" or d["question_id"] != "Q_DATE":
                continue
            if d["evaluator_name"] == "RAGChecker":
                claims = [" ".join(c) for c in d["raw"]["response_claims"]]
                sup = [any(l == "Entailment" for l in labels) for labels in d["raw"]["retrieved2response"]]
            elif d["evaluator_name"] == "ConflictScore":
                claims = d["raw"]["claims"]
                lab = d["raw"]["claim_doc_labels"]
                sup = ["SUPPORTS" in l and "CONTRADICTS" in l for l in lab]  # "conflicted" flag for CS-C
            else:
                continue
            key = (d["response_text"], tuple(claims))
            if key not in memo:
                memo[key] = em.core_select(d["response_text"], claims)
            sel = memo[key]
            base = sum(sup) / len(sup) if sup else None
            adj = sum(sup[i] for i in sel) / len(sel) if sel else None
            rows.append({"run": run, "evaluator": d["evaluator_name"], "scenario": d["scenario"],
                         "question_id": d["question_id"], "response_id": d["response_id"],
                         "metric": "faithfulness" if d["evaluator_name"] == "RAGChecker" else "cs_c",
                         "n_claims": len(claims), "n_selected": len(sel), "base": base, "core_adjusted": adj,
                         "selected": json.dumps([claims[i] for i in sel])})
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "methods_core.csv", index=False)
    print("core", len(d))


def rarag():
    rows = []
    for s in dx.build_scenarios():
        docs = s["documents"]
        ans = {d["doc_id"]: f"{d['stance']['day']} March 1990" for d in docs}
        w = {d["doc_id"]: d["oracle_reliability"] for d in docs}
        v = em.rarag_vote(ans, w)
        rows.append({"scenario": s["scenario_id"], "favours_by_reliability": s["favours_by_reliability"],
                     "favours_by_certainty": s["favours_by_certainty"], "vote_weights": json.dumps(v["weights"]),
                     "votes": json.dumps(v["votes"]), "rarag_winner": v["winner"],
                     "hedges": json.dumps({d["doc_id"]: d["source_hedge"] for d in docs})})
    pd.DataFrame(rows).to_csv(OUT / "methods_rarag.csv", index=False)
    print("rarag", len(rows))


def belem():
    pd.DataFrame(em.belem_human_table("external/llm-uncertainty-perceptions")).to_csv(OUT / "methods_belem.csv", index=False)
    print("belem ok")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    todo = sys.argv[1:] or ["granola", "rarag", "belem", "balance", "core"]
    for t in todo:
        globals()[t]()
