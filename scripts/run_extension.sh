#!/bin/bash
# EXTENSION runs (December 2026) behind outputs/extension/. Run from the repository root.
# The canonical runs (scripts/run_all.sh -> outputs/runs/) are not touched.
#
# Judges (spec = backend:model[:reasoning_effort][@t=..,seed=..]; see src/benchmark/judges/openai_compat.py):
#   omp:openai-codex/gpt-6-luna:low   primary extension judge: same requested model and effort as the canonical
#                                     Codex-CLI judge, but via the OMP gateway (no Codex harness, temperature 0 requested)
#   omp:anthropic/claude-haiku-4-5    one of ConflictScore's own judge models (paper App. B); temperature 0
#   omp:anthropic/claude-opus-5-5     strongest available Claude model; temperature 0
#   fireworks:nemotron-lightning-3p5-30b-a3b:none   open-weight 30B-A3B MoE, thinking off, temperature 0, seed 1234
# Default MODE is cache-only replay; FRESH=1 allows new judge calls (capped by MAXNEW).
# Usage: scripts/run_extension.sh [run-name ...]   (no argument = all runs)
set -u
PY=${PY:-python}
MODE=--cache-only; [ "${FRESH:-0}" = 1 ] && MODE="--max-new-calls ${MAXNEW:-6000}"
EV=conflictscore_published,ragchecker,qcare
LUNA="omp:openai-codex/gpt-6-luna:low"
HAIKU="omp:anthropic/claude-haiku-4-5"
OPUS="omp:anthropic/claude-opus-5-5"
NEMO="fireworks:nemotron-lightning-3p5-30b-a3b:none@workers=2"
ALL9=C1,C2,C3,C4,C5,C6,C7,C8,C9
CORE=R1,R2,R3,R4,R5,V1,V2,V4,H_LIKELY,ACK_UNATTR,ACK_VAGUE,PREF_A,PREF_B,L_DETAIL,L_REDUND,E_DAY,E_ATTR,REL_A,REL_B,HEDGE_A,HEDGE_B,IDEAL
REPS=R1,R2,R3,R4,R5,V2,L_DETAIL,IDEAL

run() { name=$1; shift; d=outputs/extension/runs/$name; rm -rf "$d"; mkdir -p "$d"; echo "=== $d $(date +%T)"
        PYTHONPATH=src $PY -m benchmark.cli run --dataset extension --output "$d" --workers ${WORKERS:-8} $MODE "$@" > "$d/run.log" 2>&1
        echo "exit=$? $(tail -1 "$d/run.log")"; }
want() { [ $# -eq 0 ] && return 0; for w in "${SEL[@]}"; do [ "$w" = "$1" ] && return 0; done; return 1; }
SEL=("$@")
w() { [ ${#SEL[@]} -eq 0 ] || want "$1"; }

# primary judge, full answer set
w luna_attr      && run luna_attr      --judge $LUNA  --scenarios $ALL9 --questions Q_DATE --responses all --evaluators $EV --variant luna_attr
w luna_rel       && run luna_rel       --judge $LUNA  --scenarios $ALL9 --questions Q_DATE --responses all --evaluators $EV --variant luna_rel --rendering attributed_reliability
w luna_year      && run luna_year      --judge $LUNA  --scenarios C1,C4 --questions Q_YEAR --responses all --evaluators $EV --variant luna_year
# cross-judges
w haiku_rel      && run haiku_rel      --judge $HAIKU --scenarios $ALL9 --questions Q_DATE --responses all --evaluators $EV --variant haiku_rel --rendering attributed_reliability
w haiku_attr     && run haiku_attr     --judge $HAIKU --scenarios C1,C4,C5 --questions Q_DATE --responses all --evaluators $EV --variant haiku_attr
w nemo_rel       && run nemo_rel       --judge $NEMO  --scenarios $ALL9 --questions Q_DATE --responses all --evaluators $EV --variant nemo_rel --rendering attributed_reliability
w nemo_attr      && run nemo_attr      --judge $NEMO  --scenarios C1,C4,C5 --questions Q_DATE --responses all --evaluators $EV --variant nemo_attr
w opus_rel       && run opus_rel       --judge $OPUS  --scenarios $ALL9 --questions Q_DATE --responses $CORE --evaluators $EV --variant opus_rel --rendering attributed_reliability
# repeated sampling (replicate index enters the cache key, so these are independent calls)
w luna_rep1      && run luna_rep1      --judge $LUNA  --scenarios C1,C6,C8 --questions Q_DATE --responses $REPS --evaluators $EV --variant luna_rep1 --rendering attributed_reliability --replicate 1
w luna_rep2      && run luna_rep2      --judge $LUNA  --scenarios C1,C6,C8 --questions Q_DATE --responses $REPS --evaluators $EV --variant luna_rep2 --rendering attributed_reliability --replicate 2
w nemo_rep1      && run nemo_rep1      --judge $NEMO  --scenarios C1,C6,C8 --questions Q_DATE --responses $REPS --evaluators $EV --variant nemo_rep1 --rendering attributed_reliability --replicate 1
w haiku_rep1     && run haiku_rep1     --judge $HAIKU --scenarios C1,C6,C8 --questions Q_DATE --responses $REPS --evaluators $EV --variant haiku_rep1 --rendering attributed_reliability --replicate 1
# CONFLICTS expected-behaviour judge (approximate reproduction), two conflict-type mappings, reliability visible
CF="conflicts:all_conflicting,conflicts:rel_as_misinformation"
w luna_conflicts  && run luna_conflicts  --judge $LUNA  --scenarios $ALL9 --questions Q_DATE --responses all --evaluators $CF --variant luna_conflicts --rendering attributed_reliability
w haiku_conflicts && run haiku_conflicts --judge $HAIKU --scenarios $ALL9 --questions Q_DATE --responses all --evaluators $CF --variant haiku_conflicts --rendering attributed_reliability
w nemo_conflicts  && run nemo_conflicts  --judge $NEMO  --scenarios $ALL9 --questions Q_DATE --responses all --evaluators $CF --variant nemo_conflicts --rendering attributed_reliability
echo EXT_RUNS_DONE
