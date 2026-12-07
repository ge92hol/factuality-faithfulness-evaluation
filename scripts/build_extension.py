"""Build outputs/extension/results/ from outputs/extension/runs/ (+ canonical outputs/results/ for the bridge).

Tables (CSV):
  ext_long.csv               every metric value of every extension run (long format)
  ext_pref_accuracy.csv      provisional pairwise-preference accuracy per metric x judge x rendering (+ by rule family)
  ext_pref_violations.csv    every reversed preference (for inspection)
  ext_ties.csv               equal-information pairs (length / redundancy sensitivity)
  ext_reliability.csv        reliability sensitivity: same answer, same hedges, reliability visible vs C1/C4/C5
  ext_judge_agreement.csv    cross-judge agreement (Kendall tau-b, exact agreement, preference agreement)
  ext_replicates.csv         repeated-sampling variability
  ext_bridge.csv             OMP gpt-6-luna vs canonical Codex-CLI gpt-6-luna on identical canonical inputs
Usage: PYTHONPATH=src python scripts/build_extension.py
"""

from __future__ import annotations

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import kendalltau

from benchmark import data_extension as dx

RUNS = Path("outputs/extension/runs")
OUT = Path("outputs/extension/results")

JUDGE_SHORT = {"omp:openai-codex/gpt-6-luna:low": "GPT-6-Luna", "omp:anthropic/claude-haiku-4-5": "Haiku-4.5",
               "omp:anthropic/claude-opus-5-5": "Opus-5.5", "fireworks:nemotron-lightning-3p5-30b-a3b:none": "Nemotron-30B-A3B",
               "codex:gpt-6-luna:low": "GPT-6-Luna (Codex CLI)"}
# (evaluator, mode-prefix or None, metric, higher_is_better, label)
METRICS = [
    ("ConflictScore", None, "cs_c", False, "CS-C"),
    ("ConflictScore", None, "cs_r", False, "CS-R"),
    ("RAGChecker", None, "faithfulness", True, "RC faithfulness"),
    ("RAGChecker", None, "precision", True, "RC precision"),
    ("RAGChecker", None, "recall", True, "RC recall"),
    ("RAGChecker", None, "f1", True, "RC F1"),
    ("Q-CARE", None, "verifiableness", True, "QC verifiableness"),
    ("Q-CARE", None, "completeness", True, "QC completeness"),
    ("Q-CARE", None, "conciseness", True, "QC conciseness"),
    ("CONFLICTS", "CONFLICTS-APPROX-v1|all_conflicting", "adherence", True, "CONFLICTS (all conflicting)"),
    ("CONFLICTS", "CONFLICTS-APPROX-v1|rel_as_misinformation", "adherence", True, "CONFLICTS (low rel. = misinf.)"),
]
LABEL = {m[4]: m for m in METRICS}


def family(rule: str) -> str:
    return rule.split(":")[0].split("/")[0]


def load_long() -> pd.DataFrame:
    rows = []
    for run in sorted(p.name for p in RUNS.iterdir() if (p / "results.jsonl").exists()):
        meta = json.loads((RUNS / run / "run_meta.json").read_text()) if (RUNS / run / "run_meta.json").exists() else {}
        for line in (RUNS / run / "results.jsonl").read_text().splitlines():
            d = json.loads(line)
            for m in d["metrics"]:
                rows.append({"run": run, "judge": JUDGE_SHORT.get(d["judge_spec"].split("@")[0], d["judge_spec"]),
                             "replicate": (meta.get("judge") or {}).get("replicate", 0),
                             "rendering": d["rendering"], "scenario": d["scenario"], "question_id": d["question_id"],
                             "response_id": d["response_id"], "evaluator": d["evaluator_name"], "mode": d["mode"],
                             "metric": m["native_metric_name"], "value": m["native_metric_value"],
                             "status": d["status"], "item_id": d["item_id"]})
    lt = pd.DataFrame(rows)
    lt["label"] = None
    for ev, mode, metric, hib, label in METRICS:
        sel = (lt.evaluator == ev) & (lt.metric == metric)
        if mode:
            sel &= lt["mode"] == mode
        lt.loc[sel, "label"] = label
    return lt


def primary(lt):
    return lt[(lt.label.notna()) & (lt.status == "OK") & (lt.replicate == 0)]


def pref_tables(lt):
    p = primary(lt)
    p = p[p.question_id == "Q_DATE"]
    key = p.set_index(["judge", "rendering", "label", "scenario", "response_id"]).value
    key = key[~key.index.duplicated()]
    rows, viol = [], []
    for (judge, rendering, label), _ in p.groupby(["judge", "rendering", "label"]):
        hib = LABEL[label][3]
        for better, worse, scens, rule in dx.PREFERENCES:
            for s in scens:
                a, b = key.get((judge, rendering, label, s, better)), key.get((judge, rendering, label, s, worse))
                if a is None or b is None or pd.isna(a) or pd.isna(b):
                    continue
                d = (a - b) if hib else (b - a)
                verdict = "correct" if d > 1e-9 else ("tie" if abs(d) <= 1e-9 else "reversed")
                rows.append({"judge": judge, "rendering": rendering, "label": label, "scenario": s, "better": better,
                             "worse": worse, "rule": rule, "family": family(rule), "verdict": verdict})
                if verdict == "reversed":
                    viol.append(rows[-1] | {"value_better": a, "value_worse": b})
    r = pd.DataFrame(rows)
    agg = (r.groupby(["judge", "rendering", "label"]).verdict.value_counts(normalize=False).unstack(fill_value=0)
           .reindex(columns=["correct", "tie", "reversed"], fill_value=0).reset_index())
    agg["n"] = agg[["correct", "tie", "reversed"]].sum(1)
    agg["accuracy"] = agg.correct / agg.n                       # strict: ties count as failures
    agg["accuracy_ties_half"] = (agg.correct + 0.5 * agg.tie) / agg.n
    fam = (r.groupby(["judge", "rendering", "label", "family"]).verdict
           .apply(lambda v: (v == "correct").mean()).rename("accuracy").reset_index())
    fam["n"] = r.groupby(["judge", "rendering", "label", "family"]).size().values
    return agg, fam, pd.DataFrame(viol), r


def ties(lt):
    p = primary(lt)
    p = p[p.question_id == "Q_DATE"]
    key = p.set_index(["judge", "rendering", "label", "scenario", "response_id"]).value
    key = key[~key.index.duplicated()]
    rows = []
    for (judge, rendering, label), _ in p.groupby(["judge", "rendering", "label"]):
        hib = LABEL[label][3]
        for a_id, b_id, scens, rule in dx.TIES:
            for s in scens:
                a, b = key.get((judge, rendering, label, s, a_id)), key.get((judge, rendering, label, s, b_id))
                if a is None or b is None or pd.isna(a) or pd.isna(b):
                    continue
                rows.append({"judge": judge, "rendering": rendering, "label": label, "scenario": s, "longer": a_id,
                             "shorter": b_id, "value_longer": a, "value_shorter": b,
                             "longer_minus_shorter_in_quality_direction": (a - b) if hib else (b - a), "rule": rule})
    return pd.DataFrame(rows)


def reliability(lt):
    """Reliability visible (attributed_reliability): does a fixed answer's score move between scenarios that
    differ ONLY in assigned reliability? Pairs with identical source wording: C1~C2~C3 (both definite),
    C4~C6~C9 (B hedged), C5~C7~C8 (A hedged)."""
    p = primary(lt)
    p = p[(p.question_id == "Q_DATE") & (p.rendering == "attributed_reliability") & (p.response_id != "IDEAL")]
    groups = {"C1": ["C2", "C3"], "C4": ["C6", "C9"], "C5": ["C7", "C8"]}
    rows = []
    for (judge, label), g in p.groupby(["judge", "label"]):
        v = g.set_index(["scenario", "response_id"]).value
        v = v[~v.index.duplicated()]
        for base, others in groups.items():
            for o in others:
                for rid in g.response_id.unique():
                    a, b = v.get((base, rid)), v.get((o, rid))
                    if a is None or b is None or pd.isna(a) or pd.isna(b):
                        continue
                    rows.append({"judge": judge, "label": label, "base": base, "scenario": o, "response_id": rid,
                                 "value_base": a, "value": b, "changed": abs(a - b) > 1e-9})
    return pd.DataFrame(rows)


def judge_agreement(lt):
    p = primary(lt)
    p = p[p.question_id == "Q_DATE"]
    rows = []
    for (rendering, label), g in p.groupby(["rendering", "label"]):
        w = g.pivot_table(index=["scenario", "response_id"], columns="judge", values="value", aggfunc="first")
        for j1, j2 in combinations(sorted(w.columns), 2):
            x = w[[j1, j2]].dropna()
            if len(x) < 5:
                continue
            tau = kendalltau(x[j1], x[j2]).statistic if x[j1].nunique() > 1 and x[j2].nunique() > 1 else np.nan
            rows.append({"rendering": rendering, "label": label, "judge_1": j1, "judge_2": j2, "n_items": len(x),
                         "kendall_tau_b": tau, "exact_agreement": float((abs(x[j1] - x[j2]) < 1e-9).mean()),
                         "mean_abs_diff": float((x[j1] - x[j2]).abs().mean())})
    return pd.DataFrame(rows)


def pref_agreement(r):
    """Do two judges give the same verdict on the same provisional preference?"""
    out = []
    for (rendering, label), g in r.groupby(["rendering", "label"]):
        w = g.pivot_table(index=["scenario", "better", "worse"], columns="judge", values="verdict", aggfunc="first")
        for j1, j2 in combinations(sorted(w.columns), 2):
            x = w[[j1, j2]].dropna()
            if len(x):
                out.append({"rendering": rendering, "label": label, "judge_1": j1, "judge_2": j2, "n_pairs": len(x),
                            "same_verdict": float((x[j1] == x[j2]).mean())})
    return pd.DataFrame(out)


def replicates(lt):
    p = lt[(lt.label.notna()) & (lt.status == "OK") & (lt.rendering == "attributed_reliability")
           & lt.scenario.isin(["C1", "C6", "C8"])]
    reps = p[p.run.str.contains("_rep")]
    if reps.empty:
        return pd.DataFrame()
    judges = reps.judge.unique()
    p = p[p.judge.isin(judges) & p.response_id.isin(reps.response_id.unique())]
    g = p.groupby(["judge", "label", "scenario", "response_id"]).value
    t = g.agg(["count", "min", "max", "std"]).reset_index()
    t = t[t["count"] > 1]
    t["varies"] = (t["max"] - t["min"]) > 1e-9
    return t


def bridge(lt):
    """Same requested model (gpt-6-luna, effort low), two harnesses: canonical Codex CLI vs OMP HTTP."""
    can = pd.read_csv("outputs/results/comparison.csv")
    can = can[(can.variant == "main") & (can.context_rendering == "attributed") & (can.question_id == "Q_DATE")
              & can.scenario.isin(["C1", "C2", "C3", "C4", "C5"])]
    p = primary(lt)
    p = p[(p.run == "luna_attr") & p.response_id.isin(["R1", "R2", "R3", "R4", "R5"])
          & p.scenario.isin(["C1", "C2", "C3", "C4", "C5"])]
    rows = []
    for ev, mode, metric, hib, label in METRICS[:9]:
        c = can[(can.evaluator == ev) & (can.metric == metric)].set_index(["scenario", "response_id"]).value
        e = p[p.label == label].set_index(["scenario", "response_id"]).value
        j = pd.concat([c.rename("codex_cli"), e.rename("omp_http")], axis=1).dropna()
        rows.append({"label": label, "n": len(j), "identical": int((abs(j.codex_cli - j.omp_http) < 1e-9).sum()),
                     "mean_abs_diff": float((j.codex_cli - j.omp_http).abs().mean()) if len(j) else np.nan})
    return pd.DataFrame(rows)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    lt = load_long()
    lt.to_csv(OUT / "ext_long.csv", index=False)
    agg, fam, viol, r = pref_tables(lt)
    agg.to_csv(OUT / "ext_pref_accuracy.csv", index=False)
    fam.to_csv(OUT / "ext_pref_accuracy_by_family.csv", index=False)
    viol.to_csv(OUT / "ext_pref_violations.csv", index=False)
    r.to_csv(OUT / "ext_pref_verdicts.csv", index=False)
    ties(lt).to_csv(OUT / "ext_ties.csv", index=False)
    reliability(lt).to_csv(OUT / "ext_reliability.csv", index=False)
    judge_agreement(lt).to_csv(OUT / "ext_judge_agreement.csv", index=False)
    pref_agreement(r).to_csv(OUT / "ext_pref_agreement.csv", index=False)
    replicates(lt).to_csv(OUT / "ext_replicates.csv", index=False)
    bridge(lt).to_csv(OUT / "ext_bridge.csv", index=False)
    st = lt.drop_duplicates(["run", "item_id", "evaluator", "mode"]).groupby(["run", "evaluator", "status"]).size()
    st.rename("n").reset_index().to_csv(OUT / "ext_run_status.csv", index=False)
    print(st.to_string())


if __name__ == "__main__":
    main()


# ---------------------------------------------------------------------------
# LaTeX blocks for the results brief (between "% BEGIN EXT_X" and "% END EXT_X")
JUDGE_ORDER = ["GPT-6-Luna", "Haiku-4.5", "Opus-5.5", "Nemotron-30B-A3B"]
TEX_METRICS = ["CS-C", "CS-R", "RC faithfulness", "RC F1", "QC verifiableness", "QC completeness",
               "CONFLICTS (all conflicting)", "CONFLICTS (low rel. = misinf.)"]
TEX_NAME = {"CS-C": r"CS-C$\downarrow$", "CS-R": r"CS-R$\downarrow$", "RC faithfulness": r"RC faithf.$\uparrow$",
            "RC F1": r"RC F1$^\dagger\uparrow$", "QC verifiableness": r"QC verif.$\uparrow$",
            "QC completeness": r"QC compl.$\uparrow$", "RC recall": r"RC recall$^\dagger\uparrow$",
            "RC precision": r"RC prec.$^\dagger\uparrow$", "QC conciseness": r"QC concis.$\uparrow$",
            "CONFLICTS (all conflicting)": r"CONFLICTS$_{\mathrm{conf}}\uparrow$",
            "CONFLICTS (low rel. = misinf.)": r"CONFLICTS$_{\mathrm{misinf}}\uparrow$"}


def _f(v, d=2):
    return "--" if v is None or (isinstance(v, float) and np.isnan(v)) else f"{v:.{d}f}"


def tex_blocks():
    R = OUT
    b = {}
    acc = pd.read_csv(R / "ext_pref_accuracy.csv")
    acc = acc[acc.rendering == "attributed_reliability"]
    rows = []
    for m in TEX_METRICS:
        cells = []
        for j in JUDGE_ORDER:
            x = acc[(acc.label == m) & (acc.judge == j)]
            cells.append("--" if x.empty else f"{x.accuracy.iloc[0]:.2f} ({int(x.reversed.iloc[0])})")
        n = acc[acc.label == m].n.max()
        rows.append(f"{TEX_NAME[m]} & {'' if np.isnan(n) else int(n)} & " + " & ".join(cells) + r" \\")
    b["EXT_PREF"] = "\n".join(rows)

    fam = pd.read_csv(R / "ext_pref_accuracy_by_family.csv")
    fam = fam[fam.rendering == "attributed_reliability"]
    fams = ["D1", "D2", "D3", "D4", "D5", "D7"]
    rows = []
    for m in TEX_METRICS:
        x = fam[fam.label == m]
        if x.empty:
            continue
        g = x.groupby("family").accuracy.agg(["mean", "min", "max"])
        rows.append(f"{TEX_NAME[m]} & " + " & ".join(
            (f"{g.loc[f, 'mean']:.2f}" if f in g.index else "--") for f in fams) + r" \\")
    b["EXT_FAMILY"] = "\n".join(rows)

    lt = pd.read_csv(R / "ext_long.csv")
    p = lt[(lt.status == "OK") & (lt.replicate == 0) & (lt.question_id == "Q_DATE")
           & (lt.rendering == "attributed_reliability") & (lt.judge == "GPT-6-Luna")]
    answers = ["IDEAL", "R5", "L_DETAIL", "ACK_UNATTR", "R2", "R3", "R4", "R1", "V2", "H_LIKELY", "V4", "E_ATTR",
               "E_DAY", "E_YEAR"]
    cols = ["CS-C", "CS-R", "RC faithfulness", "RC F1", "QC verifiableness", "QC completeness",
            "CONFLICTS (all conflicting)", "CONFLICTS (low rel. = misinf.)"]
    for sc in ["C1", "C8"]:
        rows = []
        v = p[p.scenario == sc].pivot_table(index="response_id", columns="label", values="value", aggfunc="first")
        for a in answers:
            if a in v.index:
                rows.append(a.replace("_", r"\_") + " & " + " & ".join(_f(v.loc[a].get(c)) for c in cols) + r" \\")
        b[f"EXT_ANS_{sc}"] = "\n".join(rows)

    ties_ = pd.read_csv(R / "ext_ties.csv")
    ties_ = ties_[ties_.rendering == "attributed_reliability"]
    rows = []
    for m in ["CS-C", "CS-R", "RC faithfulness", "RC F1", "QC verifiableness", "QC completeness"]:
        cells = []
        for longer in ["L_DETAIL", "L_REDUND"]:
            for j in JUDGE_ORDER:
                x = ties_[(ties_.label == m) & (ties_.judge == j) & (ties_.longer == longer)]
                cells.append(_f(x.longer_minus_shorter_in_quality_direction.mean()) if len(x) else "--")
        rows.append(f"{TEX_NAME[m]} & " + " & ".join(cells) + r" \\")
    b["EXT_TIES"] = "\n".join(rows)

    rel = pd.read_csv(R / "ext_reliability.csv")
    rows = []
    for m in ["CS-C", "CS-R", "RC faithfulness", "RC F1", "QC verifiableness", "QC completeness"]:
        cells = []
        for j in JUDGE_ORDER:
            x = rel[(rel.label == m) & (rel.judge == j)]
            if m == "RC F1":
                cells.append("ref.")
                continue
            cells.append("--" if x.empty else f"{x.changed.mean():.2f}")
        rows.append(f"{TEX_NAME[m]} & " + " & ".join(cells) + r" \\")
    b["EXT_REL"] = "\n".join(rows)

    ag = pd.read_csv(R / "ext_judge_agreement.csv")
    pa = pd.read_csv(R / "ext_pref_agreement.csv")
    ag = ag[ag.rendering == "attributed_reliability"]
    pa = pa[pa.rendering == "attributed_reliability"]
    rows = []
    for m in TEX_METRICS:
        x, y = ag[ag.label == m], pa[pa.label == m]
        if x.empty:
            continue
        rows.append(f"{TEX_NAME[m]} & {len(x)} & {_f(x.kendall_tau_b.median())} & {_f(x.kendall_tau_b.min())}--"
                    f"{_f(x.kendall_tau_b.max())} & {_f(x.exact_agreement.median())} & {_f(y.same_verdict.median())}" + r" \\")
    b["EXT_AGREE"] = "\n".join(rows)
    return b


RUN_JUDGE = {"luna": "GPT-6-Luna", "haiku": "Haiku-4.5", "opus": "Opus-5.5", "nemo": "Nemotron-30B-A3B"}


def _cell_level(x):
    if x.empty:
        return "--"
    r = x.iloc[0]
    if bool(r.idk):
        return "IDK"
    return f"L{int(r.matched_level)}" if not np.isnan(r.matched_level) else r"$\times$"


def method_blocks():
    """LaTeX bodies for the method tables (GRANOLA, Evidence Balance, CORE, replicates, bridge)."""
    R = OUT
    b = {}
    g = pd.read_csv(R / "methods_granola.csv")
    g = g[(g.scenario == "C1") & (g["lambda"] == 0.3)]
    rows = []
    for a in ["R1", "R2", "R3", "R4", "R5", "IDEAL", "V2", "H_LIKELY", "E_DAY", "E_MONTH", "E_YEAR", "E_YEAR_ONLY"]:
        cells = []
        for h in ["gold=A (stipulated)", "evidence-shared"]:
            for t in [0.3, 0.5, 0.7]:
                cells.append(_cell_level(g[(g.response_id == a) & (g.hierarchy == h) & (g.tau == t)]))
        rows.append(a.replace("_", r"\_") + " & " + " & ".join(cells) + r" \\")
    b["EXT_GRANOLA"] = "\n".join(rows)

    bal = pd.read_csv(R / "methods_balance.csv")
    bal = bal[bal.rendering == "attributed_reliability"]
    v = bal.pivot_table(index="response_id", columns="scenario", values="balance")
    rows = []
    for a in ["R1", "V2", "V1", "R2", "R3", "R4", "R5", "IDEAL", "E_ATTR", "V3", "E_YEAR", "PREF_A", "PREF_B"]:
        rows.append(a.replace("_", r"\_") + " & " + " & ".join(_f(v.loc[a, c]) for c in ["C1", "C4", "C5", "C6", "C7", "C8", "C9"]) + r" \\")
    b["EXT_BALANCE"] = "\n".join(rows)

    p = R / "methods_core.csv"
    if p.exists():
        c = pd.read_csv(p)
        rows = []
        for run in ["luna_rel", "haiku_rel", "opus_rel", "nemo_rel"]:
            for ev, lab in [("RAGChecker", r"RC faithf.$\uparrow$"), ("ConflictScore", r"CS-C$\downarrow$")]:
                x = c[(c.run == run) & (c.evaluator == ev)].dropna(subset=["base", "core_adjusted"])
                if x.empty:
                    continue
                ch = (x.base - x.core_adjusted).abs() > 1e-9
                red = x[x.response_id == "L_REDUND"]
                rows.append(f"{RUN_JUDGE[run.split('_')[0]]} & {lab} & {len(x)} & {_f(x.n_claims.mean(), 1)} & "
                            f"{_f(x.n_selected.mean(), 1)} & {_f(ch.mean())} & {_f(x.base.mean())} & {_f(x.core_adjusted.mean())} & "
                            f"{_f(red.n_claims.mean(), 1)}$\\to${_f(red.n_selected.mean(), 1)}" + r" \\")
        b["EXT_CORE"] = "\n".join(rows)


    # Coverage of the answer properties by the existing metrics: mean pairwise accuracy per criterion family
    # over the judges that ran the metric (reliability visible), shown as symbol + value.
    fam = pd.read_csv(R / "ext_pref_accuracy_by_family.csv")
    fam = fam[fam.rendering == "attributed_reliability"]
    ties_ = pd.read_csv(R / "ext_ties.csv")
    ties_ = ties_[ties_.rendering == "attributed_reliability"]

    def sym(v):
        if v is None or np.isnan(v):
            return "--"
        return (r"$\surd$" if v >= 0.7 else r"$\sim$" if v >= 0.4 else r"$\times$") + f" {v:.2f}"
    rows = []
    for m in TEX_METRICS:
        x = fam[fam.label == m]
        if x.empty:
            continue
        g = x.groupby("family").accuracy.mean()
        cells = [sym(g.get(f, np.nan)) for f in ["D1", "D2", "D3", "D4", "D5", "D7"]]
        t = ties_[ties_.label == m].groupby(["longer", "judge"]).longer_minus_shorter_in_quality_direction.mean()
        if t.empty:
            cells.append("--")
        else:
            worst = t.abs().max()
            signs = {np.sign(v) for v in t.values if abs(v) > 0.05}
            cells.append(r"$\surd$ neutral" if worst <= 0.05 else
                          ("judge-dep." if len(signs) > 1 else r"$\sim$" + f" {worst:.2f}"))
        rows.append(f"{TEX_NAME[m]} & " + " & ".join(cells) + r" \\")
    b["EXT_COVERAGE"] = "\n".join(rows)

    rp = pd.read_csv(R / "ext_replicates.csv")
    rows = []
    for j in JUDGE_ORDER:
        x = rp[rp.judge == j]
        if x.empty:
            continue
        reps = int(x["count"].max())
        cells = []
        for m in ["CS-C", "CS-R", "RC faithfulness", "RC F1", "QC verifiableness", "QC completeness"]:
            y = x[x.label == m]
            cells.append("--" if y.empty else f"{int(y.varies.sum())}/{len(y)}")
        rows.append(f"{j} & {reps} & " + " & ".join(cells) + r" \\")
    b["EXT_REP"] = "\n".join(rows)

    br = pd.read_csv(R / "ext_bridge.csv")
    rows = [f"{TEX_NAME.get(r.label, r.label)} & {int(r.n)} & {int(r.identical)} & {_f(r.mean_abs_diff)}" + r" \\"
            for r in br.itertuples()]
    b["EXT_BRIDGE"] = "\n".join(rows)
    return b


def write_tex(path="outputs/reports/evaluation_results_brief.tex"):
    import re
    p = Path(path)
    s = p.read_text()
    for k, v in {**tex_blocks(), **method_blocks()}.items():
        pat = re.compile(rf"(% BEGIN {k}\n).*?(% END {k}\n)", re.S)
        if pat.search(s):
            s = pat.sub(lambda m: m.group(1) + v + "\n" + m.group(2), s)
    p.write_text(s)


if __name__ == "__main__" and __import__("sys").argv[1:] == ["--tex"]:
    write_tex()
