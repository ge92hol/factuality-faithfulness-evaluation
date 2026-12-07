"""OpenAI-compatible HTTP judge: OMP auth-gateway, Fireworks AI, or a local vLLM/Ollama server.

Added for the extension experiments (Dec 2026). It reuses CodexJudge's content-addressed cache,
single-flight locking, call log, ledger scoping and new-call cap; only the transport differs.

Backends
  omp        OMP auth-gateway (OpenAI-compatible, http://127.0.0.1:4110/v1). Routes
             `anthropic/*` and `openai-codex/*` through the user's existing subscription
             logins (OAuth). The gateway bearer comes from `omp auth-gateway token`.
             `openai/*` is REFUSED: that route uses a separately billed API key.
  fireworks  https://api.fireworks.ai/inference/v1, key FIREWORKS_API_KEY from the repo's .env.
             Every call's token usage is priced and added to a persistent spend ledger;
             calls are refused once the ledger reaches the budget cap.
  local      any OpenAI-compatible server (vLLM / Ollama), base URL from LOCAL_LLM_BASE_URL.

Decoding parameters are part of the cache key (via the harness string), and are recorded with
every response together with the served model id, finish reason and system fingerprint.
Secrets are never logged or written to the cache.
"""

from __future__ import annotations

import json
import os
import subprocess
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, Optional

from .base import JudgeError
from .codex import NEUTRAL_SYSTEM, CodexJudge

REPO = Path(__file__).resolve().parents[3]
OMP_BIN = os.environ.get("OMP_BIN", os.path.expanduser("~/.local/opt/omp/omp"))
OMP_URL = os.environ.get("OMP_GATEWAY_URL", "http://127.0.0.1:4110/v1")
FIREWORKS_URL = "https://api.fireworks.ai/inference/v1"

# USD per 1M tokens (input, output), Fireworks serverless "Standard", read from
# https://fireworks.ai/pricing and the model pages on 2026-12-03.
FIREWORKS_PRICES = {
    "nemotron-lightning-3p5-30b-a3b": (0.05, 0.20),
    "glm-5p3-flash": (0.15, 0.50),
    "minimax-m3p1-flash": (0.15, 0.60),
    "deepseek-v4p1-flash": (0.30, 1.20),
}
FIREWORKS_BUDGET_USD = float(os.environ.get("FIREWORKS_BUDGET_USD", "0.80"))  # of the $1 promotional credit
SPEND_LEDGER = REPO / "cache" / "fireworks_spend.json"
_spend_lock = threading.Lock()


def _read_env_key(name: str) -> Optional[str]:
    if os.environ.get(name):
        return os.environ[name]
    env = REPO / ".env"
    if env.exists():
        for line in env.read_text().splitlines():
            k, _, v = line.partition("=")
            if k.strip() == name:
                return v.strip().strip("'\"")
    return None


def fireworks_spend() -> Dict[str, Any]:
    with _spend_lock:
        return _read_spend()


def _read_spend() -> Dict[str, Any]:  # caller holds _spend_lock; the file is replaced atomically
    if SPEND_LEDGER.exists():
        return json.loads(SPEND_LEDGER.read_text())
    return {"usd_estimated": 0.0, "prompt_tokens": 0, "completion_tokens": 0, "calls": 0}


class OpenAICompatJudge(CodexJudge):
    """Chat-completions judge with explicit, recorded decoding parameters."""

    def __init__(self, backend: str, model: str, temperature: Optional[float] = 0.0,
                 top_p: Optional[float] = None, seed: Optional[int] = None,
                 max_tokens: Optional[int] = None, reasoning_effort: Optional[str] = None,
                 strip_reasoning: bool = True, **kw):
        if backend not in ("omp", "fireworks", "local"):
            raise ValueError(backend)
        if backend == "omp" and model.startswith("openai/"):
            raise JudgeError("openai/* on the OMP gateway uses a separately billed API key; refused")
        super().__init__(model=model, reasoning_effort=reasoning_effort or "default", codex_bin=None, **kw)
        self.backend = f"http-{backend}"
        self.kind = backend
        self.temperature, self.top_p, self.seed = temperature, top_p, seed
        self.max_tokens = max_tokens
        self.req_effort = reasoning_effort
        self.strip_reasoning = strip_reasoning
        dec = {"t": temperature, "p": top_p, "s": seed, "mt": max_tokens, "e": reasoning_effort}
        # harness string enters the cache key: different decoding -> different cached judgment
        self.harness = "http-judge-v1:" + json.dumps(dec, sort_keys=True)
        self._token = None
        self._tok_lock = threading.Lock()

    # -- transport ----------------------------------------------------------
    def _bin_available(self) -> bool:
        return True

    def _base_and_key(self):
        if self.kind == "omp":
            with self._tok_lock:
                if self._token is None:
                    p = subprocess.run([OMP_BIN, "auth-gateway", "token"], capture_output=True, text=True, timeout=30)
                    self._token = (p.stdout.strip().splitlines() or [""])[-1]
                    if not self._token:
                        raise JudgeError("could not obtain OMP auth-gateway token (is the gateway running?)")
            return OMP_URL, self._token
        if self.kind == "fireworks":
            key = _read_env_key("FIREWORKS_API_KEY")
            if not key:
                raise JudgeError("FIREWORKS_API_KEY not set")
            return FIREWORKS_URL, key
        return os.environ.get("LOCAL_LLM_BASE_URL", "http://127.0.0.1:8000/v1"), os.environ.get("LOCAL_LLM_API_KEY", "none")

    def _api_model(self) -> str:
        if self.kind == "fireworks" and "/" not in self.model:
            return f"accounts/fireworks/models/{self.model}"
        return self.model

    def _check_budget(self):
        if self.kind != "fireworks":
            return
        if self.model not in FIREWORKS_PRICES:
            raise JudgeError(f"no recorded price for Fireworks model {self.model}; refusing to spend")
        if fireworks_spend()["usd_estimated"] >= FIREWORKS_BUDGET_USD:
            raise JudgeError(f"Fireworks budget cap ${FIREWORKS_BUDGET_USD:.2f} reached")

    def _book_spend(self, usage: Dict[str, Any]) -> float:
        if self.kind != "fireworks":
            return 0.0
        pin, pout = FIREWORKS_PRICES[self.model]
        pt, ct = int(usage.get("prompt_tokens") or 0), int(usage.get("completion_tokens") or 0)
        usd = pt / 1e6 * pin + ct / 1e6 * pout
        with _spend_lock:
            s = _read_spend()
            s["usd_estimated"] = round(s["usd_estimated"] + usd, 8)
            s["prompt_tokens"] += pt
            s["completion_tokens"] += ct
            s["calls"] += 1
            s["price_source"] = "fireworks.ai/pricing, read 2026-12-03 (estimate; the Fireworks bill is authoritative)"
            SPEND_LEDGER.parent.mkdir(parents=True, exist_ok=True)
            tmp = SPEND_LEDGER.with_suffix(".tmp")
            tmp.write_text(json.dumps(s, indent=1))
            tmp.replace(SPEND_LEDGER)
        return usd

    def describe(self) -> Dict[str, Any]:
        return {"backend": self.backend, "model": self.model, "api_model": self._api_model(),
                "temperature": self.temperature, "top_p": self.top_p, "seed": self.seed,
                "max_tokens": self.max_tokens, "reasoning_effort": self.req_effort,
                "harness": self.harness, "replicate": self.replicate,
                "determinism": "temperature/seed are requests; the provider does not guarantee deterministic output",
                "model_identity": "served model id recorded per uncached call (response.model)",
                **({"cache_replay_only": True} if (self.max_new_calls == 0 or self.offline) else {})}

    def _invoke(self, prompt, sys_text, output_schema):
        try:
            self._check_budget()
            base, key = self._base_and_key()
        except JudgeError as e:
            return "", {}, None, str(e)
        msgs = [{"role": "system", "content": sys_text or NEUTRAL_SYSTEM}, {"role": "user", "content": prompt}]
        body: Dict[str, Any] = {"model": self._api_model(), "messages": msgs}
        if self.temperature is not None:
            body["temperature"] = self.temperature
        if self.top_p is not None:
            body["top_p"] = self.top_p
        if self.seed is not None:
            body["seed"] = self.seed
        if self.max_tokens is not None:
            body["max_tokens"] = self.max_tokens
        if self.req_effort:
            body["reasoning_effort"] = self.req_effort
        if output_schema:
            body["response_format"] = {"type": "json_schema",
                                       "json_schema": {"name": "out", "schema": output_schema, "strict": False}}
        req = urllib.request.Request(base.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Authorization": "Bearer " + key, "Content-Type": "application/json"})
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({})) if self.kind == "omp" \
            else urllib.request.build_opener()
        out = None
        for attempt in range(8):  # rate limits (429) and transient 5xx: exponential back-off, then give up
            try:
                with opener.open(req, timeout=self.timeout_sec) as r:
                    out = json.load(r)
                break
            except urllib.error.HTTPError as e:
                msg = e.read()[:600].decode(errors="replace")
                if (e.code == 429 or e.code >= 500) and attempt < 7:
                    time.sleep(min(90, 5 * 2 ** attempt))
                    continue
                return "", {}, None, f"HTTP {e.code}: {msg}"
            except Exception as e:  # noqa: BLE001
                if attempt < 2:
                    time.sleep(5)
                    continue
                return "", {}, None, f"transport error: {type(e).__name__}: {e}"
        usage = dict(out.get("usage") or {})
        usage["usd_estimated"] = self._book_spend(usage)
        ch = (out.get("choices") or [{}])[0]
        msg = ch.get("message") or {}
        text = (msg.get("content") or "").strip()
        reasoning = msg.get("reasoning_content") or msg.get("reasoning")
        if self.strip_reasoning and "</think>" in text:  # some open models inline their reasoning
            reasoning = (reasoning or "") + text.split("</think>")[0]
            text = text.split("</think>", 1)[1].strip()
        usage["finish_reason"] = ch.get("finish_reason")
        usage["system_fingerprint"] = out.get("system_fingerprint")
        usage["reasoning_chars"] = len(reasoning or "")
        if not text:
            return "", usage, out.get("model"), f"empty content (finish_reason={ch.get('finish_reason')})"
        return text, usage, out.get("model"), None
