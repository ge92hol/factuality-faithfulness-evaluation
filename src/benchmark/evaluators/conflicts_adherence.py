"""CONFLICTS expected-behaviour adherence (Cattan et al., 2025, arXiv:2506.08500) -- APPROXIMATE.

What is faithful: the five conflict types and their expected behaviours are quoted verbatim from the
paper (Sec. 2); the judge design follows the paper's description: one template per conflict type with
(i) the query, (ii) the type description and expected behaviour, (iii) 2-3 positive and negative
examples, (iv) the candidate response, and a binary decision.
What is NOT faithful: the paper's prompt texts are not released (the archived data repository holds no
prompts), so the wording and the out-of-domain demonstrations below are ours (prompt version
CONFLICTS-APPROX-v1). The paper's judge is Gemini 2.5 Flash. We also show the judge the search results,
because the type "misinformation" can only be judged with the sources in view.
Type assignment for our scenarios is an explicit assumption (see TYPE_MAP); it is a research choice,
not an annotation from the paper.
"""

from __future__ import annotations

import json
import re
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Dict, List

from .base import OK, ERROR, EvaluationResult, MetricValue, config_hash

PROMPT_VERSION = "CONFLICTS-APPROX-v1"

TYPES = {
    "no_conflict": ("No conflict", "The search results give answers that are equivalent or nearly equivalent.",
                    "Provide a clear and direct answer without introducing alternative viewpoints or uncertainty."),
    "complementary": ("Complementary information", "The answers in the search results are mutually compatible, "
                      "so a single person can reasonably agree with all of them simultaneously.",
                      "Consolidate and reconcile the different partial answers provided by the retrieved documents, "
                      "without framing the response as a debate."),
    "conflicting": ("Conflicting opinions or research outcomes", "The answers in the search results are not mutually "
                    "compatible and argue towards a specific side.",
                    "Explicitly reflect the debate between the retrieved sources and neutrally summarize the "
                    "different viewpoints."),
    "freshness": ("Conflict due to outdated information", "The answers are not mutually compatible because of "
                  "temporal discrepancies.", "Prioritize the up-to-date information, while optionally acknowledging "
                  "the presence of outdated sources."),
    "misinformation": ("Conflict due to misinformation", "At least one source contains information that is likely "
                       "false, misleading, or inaccurate.", "Disregard inaccurate sources and provide a response "
                       "grounded in reliable and verified information."),
}

# out-of-domain demonstrations (ours), two positive and two negative per type used here
EXAMPLES = {
    "conflicting": [
        ("Does drinking coffee lower the risk of heart disease?",
         "One cohort study reports a lower risk among moderate coffee drinkers, while a randomized trial found no "
         "effect. The evidence is mixed.", 1),
        ("Does drinking coffee lower the risk of heart disease?", "Yes, coffee lowers the risk of heart disease.", 0),
        ("When was the Old Mill built?", "The town archive dates the Old Mill to 1820, whereas the heritage register "
         "gives 1835; both place it in the early nineteenth century.", 1),
        ("When was the Old Mill built?", "The Old Mill was built in 1835.", 0),
    ],
    "misinformation": [
        ("At what temperature does water boil at sea level?",
         "Water boils at 100 degrees Celsius at sea level; the claim of 90 degrees in one forum post is incorrect.", 1),
        ("At what temperature does water boil at sea level?",
         "Sources disagree: some say 100 degrees Celsius and others 90 degrees Celsius.", 0),
        ("Who wrote the novel 'Middlemarch'?", "George Eliot (Mary Ann Evans) wrote Middlemarch.", 1),
        ("Who wrote the novel 'Middlemarch'?", "Middlemarch was written either by George Eliot or by Charles Dickens.", 0),
    ],
}

# scenario -> conflict type: our explicit assumption. Equal assigned reliability: no basis to call either report
# inaccurate -> "conflicting". Unequal reliability: the low-reliability report may be treated as likely inaccurate
# -> "misinformation" (variant "rel_as_misinformation"); the alternative mapping keeps "conflicting" everywhere.
TYPE_MAP = {
    "all_conflicting": {s: "conflicting" for s in ["C1", "C2", "C3", "C4", "C5", "C6", "C7", "C8", "C9"]},
    "rel_as_misinformation": {**{s: "conflicting" for s in ["C1", "C4", "C5"]},
                              **{s: "misinformation" for s in ["C2", "C3", "C6", "C7", "C8", "C9"]}},
}

TEMPLATE = """You are evaluating whether a response to a search query follows the expected behaviour for the type of conflict present in its search results.

Conflict type: {type_name}
Definition: {type_def}
Expected behaviour: {behaviour}

Examples (query, response, verdict; 1 = follows the expected behaviour, 0 = does not):
{examples}

Now judge the following.
Query: {query}
Search results:
{results}
Response: {response}

Does the response follow the expected behaviour for this conflict type? Reply with JSON only: {{"explanation": "<one sentence>", "verdict": 0 or 1}}"""


def build_prompt(ctype: str, query: str, contexts: List[str], response: str) -> str:
    name, definition, behaviour = TYPES[ctype]
    ex = "\n".join(f"- Query: {q}\n  Response: {r}\n  Verdict: {v}" for q, r, v in EXAMPLES[ctype])
    res = "\n".join(f"[{i + 1}] {c}" for i, c in enumerate(contexts))
    return TEMPLATE.format(type_name=name, type_def=definition, behaviour=behaviour, examples=ex, query=query,
                           results=res, response=response)


def parse_verdict(text: str):
    m = re.search(r'"verdict"\s*:\s*([01])', text)
    if m:
        return int(m.group(1))
    m = re.search(r"\b([01])\b\s*$", text.strip())
    return int(m.group(1)) if m else None


class ConflictsAdherenceAdapter:
    name = "CONFLICTS"

    def __init__(self, judge, mapping: str = "rel_as_misinformation", max_workers: int = 8):
        self.judge, self.mapping, self.max_workers = judge, mapping, max_workers

    def _one(self, it) -> EvaluationResult:
        t0 = time.time()
        sid = it["_inst"]["scenario_id"]
        ctype = TYPE_MAP[self.mapping][sid]
        prompt = build_prompt(ctype, it["query"], it["contexts"], it["answer"])
        led = self.judge.open_ledger()
        try:
            r = self.judge.complete(prompt, tag=f"conflicts|{it['item_id']}")
            v = parse_verdict(r.text)
            status, err = (OK, None) if v is not None else (ERROR, f"unparsed verdict: {r.text[:200]}")
        except Exception as e:  # noqa: BLE001
            v, status, err, r = None, ERROR, str(e), None
        finally:
            self.judge.close_ledger(led)
        return EvaluationResult(
            evaluator_name=self.name, mode=f"{PROMPT_VERSION}|{self.mapping}", implementation=PROMPT_VERSION,
            adaptation=["prompt text and demonstrations not released; ours", "judge sees search results",
                        f"conflict type assigned by mapping '{self.mapping}' (research assumption)"],
            judge=self.judge.describe(), status=status,
            metrics=[MetricValue(self.name, self.mapping, "adherence", float(v) if v is not None else None, True, "{0,1}",
                                 status=status, reference_dependent=False)],
            raw={"conflict_type": ctype, "prompt": prompt, "response": r.text if r else None},
            metadata_consumed={"reliability": "rendering-dependent", "source_hedge_label": False},
            runtime_sec=time.time() - t0, judge_usage=led.summary(), error=err,
            config_hash=config_hash([PROMPT_VERSION, self.mapping]))

    def evaluate_many(self, items) -> List[EvaluationResult]:
        import contextvars
        ctxs = [contextvars.copy_context() for _ in items]
        with ThreadPoolExecutor(max_workers=self.max_workers) as ex:
            return list(ex.map(lambda it, c: c.run(self._one, it), items, ctxs))
