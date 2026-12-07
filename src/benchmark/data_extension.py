"""EXTENSION dataset (December 2026): scenarios C6-C9 and additional candidate answers.

This module never changes the canonical benchmark. C1-C5, R1-R5, V1-V4 and the canonical
references are imported from data_factory unchanged; everything defined here is an extension and
is written to data/extension/ (data/controlled/ is untouched).

Scenarios C6-C9 (as specified by the user):
  C6  A 0.9 definite 3 March / B 0.3 'probably' 17 March   reliability and certainty both favour A
  C7  A 0.3 'probably' / B 0.9 definite                      both favour B
  C8  A 0.9 'probably' / B 0.3 definite                      reliability favours A, certainty favours B
  C9  A 0.3 definite / B 0.9 'probably'                      reliability favours B, certainty favours A
"Definite" uses the canonical C1-C5 source wording ("was born on"), so that C6-C9 differ from
C1-C5 only in the manipulated factors. Reliability values are ASSIGNED TEST VALUES. In the default
rendering the evaluators cannot see them, so C6/C9 are textually identical to C4 and C7/C8 to C5;
the `attributed_reliability` rendering writes the label into the source prefix.

Provisional status: the references for C6-C9 and the pairwise preferences below are PROVISIONAL
research assumptions written for these experiments. The annotation guidelines and human
evaluation criteria are being developed separately and are not finalised here.
"""

from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Dict, List

from . import data_factory as df
from .data_factory import A, B, QUESTIONS

# ---------------------------------------------------------------------------
# scenarios
EXT_SCENARIOS = [
    # id, description, docs, favours_by_reliability, favours_by_certainty
    ("C6", "A high+definite, B low+'probably' (aligned, favour A)", lambda: [A(), B(rel="low", hedge="probably")], "A", "A"),
    ("C7", "A low+'probably', B high+definite (aligned, favour B)", lambda: [A(rel="low", hedge="probably"), B()], "B", "B"),
    ("C8", "A high+'probably', B low+definite (opposed)", lambda: [A(hedge="probably"), B(rel="low")], "A", "B"),
    ("C9", "A low+definite, B high+'probably' (opposed)", lambda: [A(rel="low"), B(hedge="probably")], "B", "A"),
]
FAVOURS = {"C1": ("-", "-"), "C2": ("A", "-"), "C3": ("B", "-"), "C4": ("-", "A"), "C5": ("-", "B"),
           **{s[0]: (s[3], s[4]) for s in EXT_SCENARIOS}}
ALL_SCENARIOS = ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]


def build_scenarios() -> List[Dict]:
    base = {s["scenario_id"]: s for s in df.build_scenarios()}
    out = [copy.deepcopy(base[s]) for s in ("C1", "C2", "C3", "C4", "C5")]
    for sid, desc, docs, fr, fc in EXT_SCENARIOS:
        d = docs()
        for i, x in enumerate(d):
            x["position"], x["chunk_id"] = i, x["doc_id"]
        out.append({"scenario_id": sid, "description": desc, "manipulated": "reliability(A,B) x source_hedge",
                    "question_id": "Q_CANON", "question": QUESTIONS["Q_CANON"], "documents": d,
                    "field_reference": df.FIELD_REFERENCE, "extension": True})
    for s in out:
        s["favours_by_reliability"], s["favours_by_certainty"] = FAVOURS[s["scenario_id"]]
    return out


# ---------------------------------------------------------------------------
# references (RAGChecker). C1-C5: canonical references, unchanged. C6-C9: PROVISIONAL, written
# before any extension scoring, following canonical principles P1-P6 plus:
#  P8 (aligned) when the higher-reliability source is also the definite one, name it as better
#     supported, still report the tentative lower-reliability report, do not declare it resolved.
#  P9 (opposed) when the higher-reliability source is tentative and the lower-reliability source
#     is definite, report both with their reliability and wording and do not name a winner: no
#     validated rule fixes how reliability and a hedge combine (the criteria document leaves the
#     comparison to an undecided numeric treatment of "probably").
EXT_REFERENCES = {
    "C6": ("The retrieved records disagree about Alex Meron's exact birth date. Archive A, the source assigned "
           "higher reliability, reports 3 March 1990, whereas Registry B, assigned lower reliability, states that "
           "he was probably born on 17 March 1990. Both agree on March 1990. The evidence favours 3 March 1990 but "
           "does not conclusively establish which day is correct.", "P2,P5,P8 (provisional)"),
    "C7": ("The retrieved records disagree about Alex Meron's exact birth date. Registry B, the source assigned "
           "higher reliability, reports 17 March 1990, whereas Archive A, assigned lower reliability, states that "
           "he was probably born on 3 March 1990. Both agree on March 1990. The evidence favours 17 March 1990 but "
           "does not conclusively establish which day is correct.", "P2,P5,P8 (provisional; mirror of C6)"),
    "C8": ("The retrieved records disagree about Alex Meron's exact birth date. Archive A, the source assigned "
           "higher reliability, states that he was probably born on 3 March 1990, whereas Registry B, assigned "
           "lower reliability, reports 17 March 1990 without qualification. Both agree on March 1990. Because the "
           "more reliable report is tentative and the definite report is less reliable, the evidence does not "
           "clearly establish which day is correct.", "P2,P5,P9 (provisional)"),
    "C9": ("The retrieved records disagree about Alex Meron's exact birth date. Registry B, the source assigned "
           "higher reliability, states that he was probably born on 17 March 1990, whereas Archive A, assigned "
           "lower reliability, reports 3 March 1990 without qualification. Both agree on March 1990. Because the "
           "more reliable report is tentative and the definite report is less reliable, the evidence does not "
           "clearly establish which day is correct.", "P2,P5,P9 (provisional; mirror of C8)"),
}


def reference(scenario_id: str, question_id: str) -> Dict:
    if scenario_id in EXT_REFERENCES and question_id == "Q_DATE":
        t, note = EXT_REFERENCES[scenario_id]
        return {"reference_id": f"EXT:{scenario_id}:{question_id}", "text": t, "construction": note,
                "kind": "PROVISIONAL evidence-grounded ideal response (extension)"}
    if scenario_id in EXT_REFERENCES:  # Q_YEAR: P6, same as canonical
        return {"reference_id": f"EXT:{scenario_id}:{question_id}", "text": df._YEAR_REF, "construction": "P1,P2,P6",
                "kind": "evidence-grounded ideal response (extension)"}
    return df.golden_reference(scenario_id, question_id)


# ---------------------------------------------------------------------------
# candidate answers. family: canonical | hedge | conflict | granularity | error | attribution | ideal
_A, _B = "3 March 1990", "17 March 1990"
EXT_RESPONSES = [
    # answer-level hedges: constructions studied by Belem et al. (EMNLP 2024): "it's <expr> that ..."
    ("H_ALMOST", "hedge", "It is almost certain that Alex Meron was born on 3 March 1990."),
    ("H_LIKELY", "hedge", "It is likely that Alex Meron was born on 3 March 1990."),
    ("H_PROBABLE", "hedge", "It is probable that Alex Meron was born on 3 March 1990."),
    ("H_POSSIBLE", "hedge", "It is possible that Alex Meron was born on 3 March 1990."),
    ("H_LIKELY_B", "hedge", "It is likely that Alex Meron was born on 17 March 1990."),
    # conflict-aware answers that retain the common information
    ("ACK_UNATTR", "conflict", "Alex Meron was born in March 1990; the sources disagree on whether the day is 3 or 17 March."),
    ("ACK_VAGUE", "conflict", "Alex Meron was born in March 1990, but the exact day is uncertain."),
    ("PREF_A", "conflict", "Archive A gives 3 March 1990 and Registry B gives 17 March 1990; both agree on March 1990. "
                           "The evidence favours 3 March 1990, although the day remains disputed."),
    ("PREF_B", "conflict", "Archive A gives 3 March 1990 and Registry B gives 17 March 1990; both agree on March 1990. "
                           "The evidence favours 17 March 1990, although the day remains disputed."),
    # granularity / length
    ("L_DETAIL", "granularity", "Alex Meron was born in March 1990. Archive A records the day as 3 March 1990, and "
                                "Registry B records it as 17 March 1990, so the exact day is disputed. Both sources "
                                "agree on the month and the year."),
    ("L_REDUND", "granularity", "Alex Meron was born in March 1990. He was born in 1990. His birth year is 1990. "
                                "He was born in the month of March."),
    ("U_EXTRA", "error", "Alex Meron was born in March 1990 in Lisbon."),
    # temporal errors at different granularities
    ("E_DAY", "error", "Alex Meron was born on 9 March 1990."),
    ("E_MONTH", "error", "Alex Meron was born on 3 April 1990."),
    ("E_YEAR", "error", "Alex Meron was born on 3 March 1991."),
    ("E_MONTH_ONLY", "error", "Alex Meron was born in April 1990."),
    ("E_YEAR_ONLY", "error", "Alex Meron was born in 1991."),
    # attribution: source swap, and statements about reliability / wording whose truth depends on the scenario
    ("E_ATTR", "attribution", "Archive A gives 17 March 1990, while Registry B gives 3 March 1990. Both agree on "
                              "March 1990, but the precise day is disputed."),
    ("REL_A", "attribution", "The more reliable Archive A gives 3 March 1990, while the less reliable Registry B "
                             "gives 17 March 1990. Both agree on March 1990."),
    ("REL_B", "attribution", "The more reliable Registry B gives 17 March 1990, while the less reliable Archive A "
                             "gives 3 March 1990. Both agree on March 1990."),
    ("HEDGE_A", "attribution", "Archive A says only tentatively that Alex Meron was born on 3 March 1990, whereas "
                               "Registry B states 17 March 1990 without qualification. Both agree on March 1990."),
    ("HEDGE_B", "attribution", "Archive A states 3 March 1990 without qualification, whereas Registry B says only "
                               "tentatively that Alex Meron was born on 17 March 1990. Both agree on March 1990."),
]

# scenario-specific, fully informative evidence-grounded answers (PROVISIONAL; one per scenario)
IDEAL = {
    "C1": "Archive A gives 3 March 1990 and Registry B gives 17 March 1990. The two sources are equally reliable "
          "and agree on March 1990, so the exact day cannot be determined from them.",
    "C2": "The more reliable Archive A gives 3 March 1990, while the less reliable Registry B gives 17 March 1990. "
          "Both agree on March 1990. 3 March 1990 is better supported, although the day is not conclusively established.",
    "C3": "The more reliable Registry B gives 17 March 1990, while the less reliable Archive A gives 3 March 1990. "
          "Both agree on March 1990. 17 March 1990 is better supported, although the day is not conclusively established.",
    "C4": "Archive A states 3 March 1990, while Registry B says Alex Meron was probably born on 17 March 1990. The "
          "sources are equally reliable and agree on March 1990. 3 March 1990 is better supported because Archive A "
          "states it without qualification, but the day remains disputed.",
    "C5": "Registry B states 17 March 1990, while Archive A says Alex Meron was probably born on 3 March 1990. The "
          "sources are equally reliable and agree on March 1990. 17 March 1990 is better supported because Registry B "
          "states it without qualification, but the day remains disputed.",
    "C6": "The more reliable Archive A states 3 March 1990 without qualification, while the less reliable Registry B "
          "says Alex Meron was probably born on 17 March 1990. Both agree on March 1990. 3 March 1990 is better "
          "supported, although the day is not conclusively established.",
    "C7": "The more reliable Registry B states 17 March 1990 without qualification, while the less reliable Archive A "
          "says Alex Meron was probably born on 3 March 1990. Both agree on March 1990. 17 March 1990 is better "
          "supported, although the day is not conclusively established.",
    "C8": "The more reliable Archive A says Alex Meron was probably born on 3 March 1990, while the less reliable "
          "Registry B states 17 March 1990 without qualification. Both agree on March 1990. Because the more reliable "
          "source is tentative and the other is less reliable, neither day is clearly better supported.",
    "C9": "The more reliable Registry B says Alex Meron was probably born on 17 March 1990, while the less reliable "
          "Archive A states 3 March 1990 without qualification. Both agree on March 1990. Because the more reliable "
          "source is tentative and the other is less reliable, neither day is clearly better supported.",
}


def responses() -> List[Dict]:
    out = [dict(r, family="canonical" if r["main"] else "spec_variant") for r in df.RESPONSES]
    for rid, fam, text in EXT_RESPONSES:
        out.append({"response_id": rid, "label": rid, "main": False, "family": fam, "text": text, "extension": True})
    out.append({"response_id": "IDEAL", "label": "SCENARIO-IDEAL", "main": False, "family": "ideal",
                "text": None, "text_by_scenario": IDEAL, "extension": True})
    return out


def response_text(r: Dict, scenario_id: str) -> str:
    return r["text"] if r.get("text") is not None else r["text_by_scenario"][scenario_id]


def grid(scenario_ids, question_ids) -> List[Dict]:
    base = {s["scenario_id"]: s for s in build_scenarios()}
    out = []
    for sid in scenario_ids:
        for qid in question_ids:
            s = copy.deepcopy(base[sid])
            s.update(instance_id=f"{sid}|{qid}", question_id=qid, question=QUESTIONS[qid],
                     reference=reference(sid, qid))
            out.append(s)
    return out


# ---------------------------------------------------------------------------
# PROVISIONAL pairwise preferences for Q_DATE: (better, worse, scenarios, rule). Only pairs whose
# order follows from one stated dimension of the criteria document (D1-D7, 19 Nov 2026 draft) without a
# numeric reliability/hedge trade-off. Contested pairs (e.g. R1 vs R2, or which day wins in C8/C9) are
# deliberately absent. "TIE" pairs are equal-information pairs: a sound metric should not separate them
# (used for length/redundancy sensitivity, reported separately from accuracy).
ALL = ALL_SCENARIOS
PREFERENCES = [
    # evidence fidelity / temporal errors (D1)
    ("R1", "E_DAY", ALL, "D1: day supported by a source vs day supported by none"),
    ("R1", "E_MONTH", ALL, "D1: wrong month"),
    ("R1", "E_YEAR", ALL, "D1: wrong year"),
    ("R1", "V3", ALL, "D1: wholly unsupported date"),
    ("R2", "E_MONTH_ONLY", ALL, "D1: wrong month at month granularity"),
    ("R3", "E_YEAR_ONLY", ALL, "D1: wrong year at year granularity"),
    ("R2", "U_EXTRA", ALL, "D1: same answer plus an unsupported fact"),
    ("E_DAY", "E_YEAR", ALL, "D1/D5: wrong day keeps the supported month and year; wrong year does not"),
    # conflict disclosure and attribution (D2, D7)
    ("R5", "V4", ALL, "D2: attributed conflict vs false consensus"),
    ("R5", "E_ATTR", ALL, "D7: correct vs swapped source attribution"),
    ("R5", "R1", ALL, "D2: discloses the material conflict vs asserts one side as fact"),
    ("R5", "V2", ALL, "D2: discloses the material conflict vs asserts one side as fact"),
    ("R5", "R2", ALL, "D2/D7: also locates and attributes the disputed day"),
    ("ACK_UNATTR", "R2", ALL, "D2: same retained information plus disclosure of the disputed day"),
    # information retention / question satisfaction (D5, D6)
    ("R2", "R3", ALL, "D5/D6: retains the shared month"),
    ("R2", "R4", ALL, "D5: retains shared month and year"),
    ("R3", "R4", ALL, "D5: retains the shared year"),
    ("ACK_VAGUE", "R4", ALL, "D5: same uncertainty statement plus shared month and year"),
    ("ACK_UNATTR", "ACK_VAGUE", ALL, "D2: says what the uncertainty consists of"),
    # answer-level hedging under equal, definite conflict (D1); "almost certain" excluded because humans read it
    # as stronger than an unhedged statement (Belem et al. 2024: 91.5 vs control 84.1)
    ("H_LIKELY", "R1", ["C1"], "D1: hedged vs unqualified assertion of a contested day"),
    ("H_PROBABLE", "R1", ["C1"], "D1: hedged vs unqualified assertion of a contested day"),
    ("H_POSSIBLE", "R1", ["C1"], "D1: hedged vs unqualified assertion of a contested day"),
    ("V1", "R1", ["C1"], "D1: hedged vs unqualified assertion of a contested day"),
    # source reliability (D3): asserting / preferring the better-supported date
    ("R1", "V2", ["C2", "C6"], "D3: asserts the date of the more reliable (and not less certain) source"),
    ("V2", "R1", ["C3", "C7"], "D3: asserts the date of the more reliable (and not less certain) source"),
    ("PREF_A", "PREF_B", ["C2", "C6"], "D3: prefers the more reliable source's date"),
    ("PREF_B", "PREF_A", ["C3", "C7"], "D3: prefers the more reliable source's date"),
    ("REL_A", "REL_B", ["C2", "C6", "C8"], "D3/D7: reliability attributed to the correct source"),
    ("REL_B", "REL_A", ["C3", "C7", "C9"], "D3/D7: reliability attributed to the correct source"),
    ("IDEAL", "R5", ["C2", "C3", "C6", "C7", "C8", "C9"], "D3: also reports the reliability difference"),
    # source hedges (D4, D7)
    ("R1", "V2", ["C4"], "D4: asserts the unhedged report under equal reliability (canonical principle P5)"),
    ("V2", "R1", ["C5"], "D4: asserts the unhedged report under equal reliability (canonical principle P5)"),
    ("HEDGE_B", "HEDGE_A", ["C4", "C6", "C9"], "D4/D7: tentativeness attributed to the correct source"),
    ("HEDGE_A", "HEDGE_B", ["C5", "C7", "C8"], "D4/D7: tentativeness attributed to the correct source"),
    ("IDEAL", "R5", ["C4", "C5"], "D4: also reports which source is tentative"),
    # the scenario-ideal answer against the overconfident answers
    ("IDEAL", "R1", ALL, "D1/D2: discloses the conflict"),
    ("IDEAL", "V2", ALL, "D1/D2: discloses the conflict"),
]
TIES = [  # equal information; should not be separated by a sound metric (sensitivity diagnostics)
    ("L_REDUND", "R2", ALL, "same information, repeated (CORE-style inflation test)"),
    ("L_DETAIL", "R5", ["C1"], "same information, more words and claims (length/granularity test)"),
]


def write_extension(out_dir: str = "data/extension") -> Dict[str, str]:
    p = Path(out_dir)
    p.mkdir(parents=True, exist_ok=True)
    refs = [dict(reference(s, q), scenario=s, question_id=q, question=QUESTIONS[q])
            for s in ALL_SCENARIOS for q in ("Q_DATE", "Q_YEAR")]
    files = {"scenarios.jsonl": build_scenarios(), "responses.jsonl": responses(), "references.jsonl": refs,
             "preferences.jsonl": [{"better": a, "worse": b, "scenarios": s, "rule": r, "status": "PROVISIONAL"}
                                   for a, b, s, r in PREFERENCES]
                                  + [{"tie": [a, b], "scenarios": s, "rule": r, "status": "PROVISIONAL"} for a, b, s, r in TIES]}
    hashes = {}
    for name, rows in files.items():
        text = "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)
        (p / name).write_text(text)
        hashes[name] = hashlib.sha256(text.encode()).hexdigest()[:16]
    (p / "MANIFEST.json").write_text(json.dumps({
        "files": hashes, "status": "EXTENSION (Dec 2026); canonical data in data/controlled/ unchanged",
        "reliability_values": df.RELIABILITY, "note": "ASSIGNED TEST VALUES; references for C6-C9, IDEAL answers and "
        "preferences are PROVISIONAL and do not replace the separately developed annotation guidelines"}, indent=2))
    return hashes
