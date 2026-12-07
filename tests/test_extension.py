"""Offline tests for the December 2026 extension (no judge calls, no model downloads)."""

import math

import pytest

from benchmark import data_extension as dx
from benchmark import data_factory as df
from benchmark import extension_methods as em
from benchmark.evaluators.conflicts_adherence import TYPE_MAP, build_prompt, parse_verdict


def test_canonical_data_untouched():
    canon = {s["scenario_id"]: s for s in df.build_scenarios()}
    ext = {s["scenario_id"]: s for s in dx.build_scenarios()}
    for sid in ["C1", "C2", "C3", "C4", "C5"]:
        assert [d["content"] for d in ext[sid]["documents"]] == [d["content"] for d in canon[sid]["documents"]]
        assert [d["oracle_reliability"] for d in ext[sid]["documents"]] == \
               [d["oracle_reliability"] for d in canon[sid]["documents"]]
    for r in df.RESPONSES:
        assert dx.response_text(next(x for x in dx.responses() if x["response_id"] == r["response_id"]), "C1") == r["text"]
    assert dx.reference("C1", "Q_DATE")["text"] == df.GOLDEN_C1_DATE


@pytest.mark.parametrize("sid,ra,ha,rb,hb", [("C6", .9, None, .3, "probably"), ("C7", .3, "probably", .9, None),
                                             ("C8", .9, "probably", .3, None), ("C9", .3, None, .9, "probably")])
def test_new_scenarios_as_specified(sid, ra, ha, rb, hb):
    s = {x["scenario_id"]: x for x in dx.build_scenarios()}[sid]
    a, b = s["documents"]
    assert (a["source_name"], a["oracle_reliability"], a["source_hedge"], a["stance"]["day"]) == ("Archive A", ra, ha, 3)
    assert (b["source_name"], b["oracle_reliability"], b["source_hedge"], b["stance"]["day"]) == ("Registry B", rb, hb, 17)


def test_default_rendering_hides_reliability():
    s = {x["scenario_id"]: x for x in dx.build_scenarios()}
    txt = lambda sid, r: [df.render_doc(d, r) for d in s[sid]["documents"]]
    assert txt("C6", "attributed") == txt("C4", "attributed") == txt("C9", "attributed")
    assert txt("C7", "attributed") == txt("C5", "attributed") == txt("C8", "attributed")
    assert txt("C6", "attributed_reliability") != txt("C9", "attributed_reliability")


def test_preferences_reference_known_answers():
    ids = {r["response_id"] for r in dx.responses()}
    for a, b, scens, rule in dx.PREFERENCES + dx.TIES:
        assert a in ids and b in ids and set(scens) <= set(dx.ALL_SCENARIOS) and rule
    # no pair is asserted in both directions for the same scenario
    seen = {(a, b, s) for a, b, sc, _ in dx.PREFERENCES for s in sc}
    assert not any((b, a, s) in seen for a, b, s in seen)


def test_granola_definition():
    h = em.GRANOLA_HIERARCHIES["gold=A (stipulated)"]
    g = em.granola("Alex Meron was born on 3 March 1990.", h, tau=0.7, lam=0.3)
    assert g["matched_level"] == 1 and g["granola_informativeness"] == 1.0
    g = em.granola("Alex Meron was born in 1990.", h, tau=0.7, lam=0.3)
    assert g["matched_level"] == 3 and math.isclose(g["granola_informativeness"], math.exp(-0.6))
    # token F1 at tau=0.5 cannot separate days: 3 vs 17 March has F1 = 2/3
    assert math.isclose(em.token_f1("3 March 1990", "17 March 1990"), 2 / 3)
    g = em.granola("The exact date of birth is uncertain.", h, tau=0.5, lam=0.3)
    assert g["idk"] and g["granola_informativeness"] == 0.0 and g["granola_accuracy"] is None


def test_balance_two_sources_closed_form():
    class Fake(em.EvidenceBalanceScorer):
        def __init__(self, table):
            self.table = table

        def v(self, evidence, response):
            return self.table[evidence]
    t = {(): -3.0, ("A",): -1.0, ("B",): -2.5, ("A", "B"): -0.8}
    b = Fake(t).balance(["A", "B"], "r")
    phi_a = 0.5 * ((t[("A",)] - t[()]) + (t[("A", "B")] - t[("B",)]))
    phi_b = 0.5 * ((t[("B",)] - t[()]) + (t[("A", "B")] - t[("A",)]))
    assert math.isclose(b["phi"][0], phi_a) and math.isclose(b["phi"][1], phi_b)
    pa, pb = phi_a / (phi_a + phi_b), phi_b / (phi_a + phi_b)
    assert math.isclose(b["balance"], abs(pa - pb))  # n = 2: normalised Gini = |p_A - p_B|


def test_rarag_vote():
    v = em.rarag_vote({"A": "3 March", "B": "17 March"}, {"A": 0.9, "B": 0.3})
    assert v["winner"] == "3 March" and v["weights"] == pytest.approx({"A": 0.8, "B": -0.4})
    assert em.rarag_vote({"A": "x", "B": "y"}, {"A": 0.9, "B": 0.9})["winner"] == "tie"


def test_conflicts_prompt_and_parser():
    p = build_prompt("misinformation", "Q?", ["[Source: A] x"], "answer")
    assert "Disregard inaccurate sources" in p and "[1] [Source: A] x" in p
    assert parse_verdict('{"explanation": "ok", "verdict": 1}') == 1
    assert parse_verdict('{"verdict":0}') == 0 and parse_verdict("no idea") is None
    assert set(TYPE_MAP["rel_as_misinformation"]) == set(dx.ALL_SCENARIOS)
