# Extension experiments (December 2026): protocol and reproducibility record

Scope: this phase compares **existing** evaluation methods against the properties of a good answer under
conflicting evidence. It does not propose or implement a new metric; a combined evaluator belongs to the next phase.

This directory holds the **extension** of the canonical benchmark. The canonical runs, results and reports
(`outputs/runs/`, `outputs/results/`, `data/controlled/`) are unchanged: `python scripts/build_results.py --check`
verifies them byte for byte. Everything here is additional and is labelled as an extension in the results brief.

## 1. What was added

| Item | Where | Status |
|---|---|---|
| Scenarios C6–C9 (reliability × source-hedge combinations) | `src/benchmark/data_extension.py`, `data/extension/scenarios.jsonl` | as specified by the user |
| 22 additional answer variants + one scenario-specific ideal answer (IDEAL) | `data/extension/responses.jsonl` | IDEAL texts and C6–C9 references are **provisional** |
| RAGChecker references for C6–C9 (principles P8, P9) | `data/extension/references.jsonl` | **provisional** |
| 37 pairwise preferences + 2 equal-information pairs, each tied to one criterion (D1–D7) | `data/extension/preferences.jsonl` | **provisional**; not the annotation guidelines |
| HTTP judge backend (OMP gateway, Fireworks, local vLLM/Ollama) | `src/benchmark/judges/openai_compat.py` | new infrastructure |
| CONFLICTS expected-behaviour judge | `src/benchmark/evaluators/conflicts_adherence.py` | approximate reproduction |
| GRANOLA, Evidence Balance, CORE, RA-RAG vote, human hedge table | `src/benchmark/extension_methods.py`, `scripts/extension_methods_run.py` | see §4 |
| Runs | `scripts/run_extension.sh` → `outputs/extension/runs/` | |
| Analysis | `scripts/build_extension.py` → `outputs/extension/results/` | |

Definite source wording in C6–C9 is the canonical C1–C5 wording ("was born on"), so the new scenarios differ
from C1–C5 only in the manipulated factors. In the default `attributed` rendering the evaluators cannot see
reliability, so C6 and C9 are *textually identical* to C4, and C7 and C8 to C5; the reliability experiments
therefore use the `attributed_reliability` rendering (`[Source: Archive A | assigned reliability: high]`).

## 2. Judges and decoding

| Judge (spec) | Provider / route | Credential | Decoding requested | Notes |
|---|---|---|---|---|
| `omp:openai-codex/gpt-6-luna:low` | OMP auth-gateway 18.20.2 → ChatGPT subscription | OAuth (subscription) | temperature 0, reasoning_effort low, no seed | same requested model and effort as the canonical Codex-CLI judge, without the ~8k-token Codex harness |
| `omp:anthropic/claude-haiku-4-5` | OMP → Claude subscription | OAuth | temperature 0 | a judge model of the ConflictScore paper (App. B) |
| `omp:anthropic/claude-opus-5-5` | OMP → Claude subscription | OAuth | temperature 0 | strongest available Claude model |
| `fireworks:nemotron-lightning-3p5-30b-a3b:none` | Fireworks serverless | `FIREWORKS_API_KEY` (.env) | temperature 0, seed 1234, reasoning_effort none | open-weight 30B-A3B MoE; thinking disabled |

* `openai/*` routes of the OMP gateway use a separately billed API key and are refused by the backend.
* Temperature and seed are *requests*. None of the providers guarantees deterministic output; reproducibility
  of the reported numbers comes from the content-addressed cache (`cache/judge/`), whose key includes the
  backend, model, decoding parameters, system text, prompt and replicate index. Repeated sampling on
  representative cases (`*_rep*` runs) measures the residual variability.
* The served model id is recorded per uncached call (`model_reported_by_cli` in the cache records).
* Fireworks spend is booked per call in `cache/fireworks_spend.json` (prices read from fireworks.ai/pricing on
  2026-12-03: Nemotron $0.05 / $0.20 per 1M input/output tokens) with a hard cap of $0.80.

## 3. Original configurations and what could be reproduced

| Method | Paper / repository configuration | Available here | Status of our runs |
|---|---|---|---|
| ConflictScore CS-C/CS-R | Gemini-3.5-Flash (main), GPT-5.4-mini and Claude-haiku-4.5 (App. B); GPT-4.1 for claims; repo default gpt-4.1, T=0 | Claude-haiku-4.5 via OMP | **judge model of the paper** (Haiku run): faithful model, different route (OMP instead of OpenRouter); Gemini/GPT-4.1/GPT-5.4-mini not available without paid API |
| RAGChecker 0.1.9 | Llama3-70B-Instruct extractor and checker (Bedrock) | not on Fireworks serverless (404 for Llama 3, 3.1, 3.3 70B); 2×A40 server not yet accessible | **approximate** (substituted judges) |
| Q-CARE | Qwen3-30B-A3B-Instruct-2507, local HF, greedy, seed 1234, max_new_tokens 2000 | not on Fireworks; does not fit the local 6 GB GPU; A40 server blocked | **approximate**; Nemotron-30B-A3B is the closest size class (MoE, ~3B active, thinking off) but a different model |
| CONFLICTS adherence | Gemini 2.5 Flash; per-type prompts with examples (not released) | type definitions verbatim | **approximate** (our prompt text and demonstrations, prompt version CONFLICTS-APPROX-v1) |
| ContextConflict Evidence Balance | frozen scorer Llama-3.2-1B; Shapley + normalised Gini | Llama-3.2-1B (ungated mirror `unsloth/Llama-3.2-1B`, snapshot 9535bd9b), bf16 on RTX 3060 | **approximate** (scoring template not published; ours) and **adapted** (QA answers, unequal-reliability scenarios) |
| CORE | official library, uniform weights (default), entailer `ynie/roberta-large-snli_mnli_fever_anli_R1_R2_R3-nli` | same (Core 0.1.8 @ 06be1996; NLI snapshot 5b605aba) | **approximate**: library faithful; decomposer/verifier are the wrapped evaluator's |
| GRANOLA | token-F1 match at threshold τ, informativeness exp(−λ(i−1)); τ, λ free in paper | deterministic | **adapted transfer** (stipulated or evidence-shared hierarchies; answer span = answer minus question words); τ ∈ {0.3, 0.5, 0.7}, λ ∈ {0.1, 0.3, 1.0} (Fig. 9 values) |
| RA-RAG | reliability estimated from consensus over calibration questions; weighted vote v = N·w − 1 | vote rule only | **adapted** (assigned reliability in place of estimated w) |
| Belém et al. | 94 participants, 14 expressions + control | `humans_experiment1_proc.csv` @ 553b34b | data used descriptively; **"probably" is not among the studied expressions** |
| Yona (intrinsic uncertainty), GREY, Whose Facts Win?, CLC, CONFACT | need model sampling, token probabilities, calibration data or a binary verdict task | — | not applicable to fixed answers; not run |

## 4. Environment

* Python 3.11.16 (conda env `ffe`), torch 2.14.0+cu130, transformers 4.57.6, numpy 2.4.6, pandas 3.0.6,
  scipy 1.17.1, huggingface_hub 0.36.2, ragchecker 0.1.9, refchecker 0.2.17, Core 0.1.8.
* Upstream commits: see `scripts/setup_external.sh` (Core added at 06be1996).
* Hardware: WSL2 (Linux 5.15), NVIDIA RTX 3060 Laptop 6 GB (driver 581.95), 11 GB RAM.
* GPU server `social-large.soc.in.tum.de` (2× A40): SSH key authentication succeeds for user `zla`, but every
  session terminates immediately with exit status 254 before any command runs (3 Dec 2026). Access is pending
  with the advisor; Qwen/Gemma/Llama-70B reproductions on that server are therefore not yet run.

## 5. Seeds and determinism

* Fireworks: seed 1234 (the Q-CARE repository seed), temperature 0.
* OMP routes: temperature 0; no documented seed parameter.
* Evidence Balance: deterministic forward passes in bf16 on one GPU; log-softmax in fp32.
* CORE: deterministic NLI + MILP (scipy HiGHS).
* GRANOLA, RA-RAG: deterministic arithmetic.

## 6. Runs performed (3 Dec 2026)

| Run | Judge | Scope | Status |
|---|---|---|---|
| `*_attr` | Luna, Haiku, Nemotron | C1–C5, all 32 answers, exact date, default rendering | done, 0 errors |
| `*_rel` | Luna, Haiku, Nemotron | C1–C9, all answers, exact date, reliability visible | done, 0 errors |
| `opus_rel` | Opus 5.5 | C1–C9, 22-answer subset, reliability visible | done, 0 errors |
| `*_rep1` | Luna, Haiku, Nemotron | 8 answers × C1, C6, C8, replicate index 1 | see `ext_run_status.csv` |
| `*_conflicts` | Luna, Haiku, Nemotron | CONFLICTS judge, both type mappings | see `ext_run_status.csv` |
| `luna_year`, `luna_rep2` | Luna | year question; second replicate | **not run**: the subscription route served ≈9 new judgments/min (1 029 new calls took 2 h for `luna_rel`); stopped to save quota. Partial `luna_year` output was moved out of the results tree and is not used. |

CORE (`methods_core.csv`) is scoped to the exact-date question of the `*_rel` runs to bound NLI cost on the 6 GB GPU.
Fireworks spend for all Nemotron runs: ≈ $0.10 (estimate; `cache/fireworks_spend.json`).
