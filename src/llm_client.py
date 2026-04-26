from __future__ import annotations

import json
import os
import re
from typing import Any, Dict, List, Optional


# --- Default models per provider (overridable via LLM_MODEL env var) ----
_DEFAULT_MODELS = {
    "groq":      "llama-3.3-70b-versatile",
    "openai":    "gpt-4o-mini",
    "anthropic": "claude-sonnet-4-5",
}


def _provider() -> str:
    """Resolve the active provider, with key-based auto-detect."""
    forced = os.environ.get("LLM_PROVIDER", "").strip().lower()
    if forced in ("groq", "openai", "anthropic", "none"):
        return forced
    # Auto-detect: prefer Groq (free tier) -> OpenAI -> Anthropic.
    if os.environ.get("GROQ_API_KEY"):
        return "groq"
    if os.environ.get("OPENAI_API_KEY"):
        return "openai"
    if os.environ.get("ANTHROPIC_API_KEY"):
        return "anthropic"
    return "none"


def _model() -> str:
    override = os.environ.get("LLM_MODEL", "").strip()
    if override:
        return override
    return _DEFAULT_MODELS.get(_provider(), "")


def is_available() -> bool:
    """True iff a real LLM provider is configured."""
    p = _provider()
    if p == "none":
        return False
    if p == "groq" and not os.environ.get("GROQ_API_KEY"):
        return False
    if p == "openai" and not os.environ.get("OPENAI_API_KEY"):
        return False
    if p == "anthropic" and not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    return True


def provider_info() -> Dict[str, str]:
    """Tiny diagnostic blob — used by /healthz and the admin debug strip."""
    return {
        "provider": _provider(),
        "model": _model(),
        "available": "yes" if is_available() else "no",
    }


# ---------------------------------------------------------------------------
# Core chat() — every LLM call goes through here
# ---------------------------------------------------------------------------

def chat(
    system: str,
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.6,
    max_tokens: int = 500,
    json_mode: bool = False,
) -> Optional[str]:
    """
    Send a multi-turn message list and return the assistant's text reply.

    `messages` is a list of {"role": "user"|"assistant", "content": "..."}.
    Returns None on any failure — callers must handle None gracefully and
    fall back to the deterministic engine. When `json_mode=True` we ask the
    provider to constrain the response to a single JSON object (Groq /
    OpenAI both honour `response_format={"type":"json_object"}`).
    """
    p = _provider()
    if p == "none":
        return None
    try:
        if p == "groq":
            return _chat_openai_compat(
                base_url="https://api.groq.com/openai/v1",
                api_key=os.environ["GROQ_API_KEY"],
                model=_model(),
                system=system,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        if p == "openai":
            return _chat_openai_compat(
                base_url=os.environ.get("OPENAI_BASE_URL", "https://api.openai.com/v1"),
                api_key=os.environ["OPENAI_API_KEY"],
                model=_model(),
                system=system,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                json_mode=json_mode,
            )
        if p == "anthropic":
            return _chat_anthropic(
                api_key=os.environ["ANTHROPIC_API_KEY"],
                model=_model(),
                system=system,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
            )
    except Exception as exc:  # pragma: no cover - network/path
        import sys
        print(f"[llm_client] {p} call failed: {exc!r}", file=sys.stderr)
        return None
    return None


def chat_json(
    system: str,
    messages: List[Dict[str, str]],
    *,
    temperature: float = 0.2,
    max_tokens: int = 400,
) -> Optional[Dict[str, Any]]:
    """
    Like `chat()` but parses the model's reply as JSON. Forces JSON mode on
    OpenAI-compatible providers, then tolerates ```json fences``` and stray
    prose if the model ignores the instruction anyway.
    """
    raw = chat(system, messages, temperature=temperature,
               max_tokens=max_tokens, json_mode=True)
    if not raw:
        import sys
        print("[llm_client] chat_json: empty response from provider",
              file=sys.stderr)
        return None
    parsed = _extract_json(raw)
    if parsed is None:
        import sys
        print(f"[llm_client] chat_json: failed to parse JSON. Raw: {raw[:300]!r}",
              file=sys.stderr)
    return parsed


def _extract_json(text: str) -> Optional[Dict[str, Any]]:
    text = text.strip()
    # strip ``` fences
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*", "", text)
        text = re.sub(r"\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try to find the first {...} block
    m = re.search(r"\{[\s\S]*\}", text)
    if m:
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None
    return None


# ---------------------------------------------------------------------------
# OpenAI-compatible HTTP path (Groq, OpenAI, OpenRouter, Together, Ollama)
# ---------------------------------------------------------------------------

def _chat_openai_compat(
    *, base_url: str, api_key: str, model: str,
    system: str, messages: List[Dict[str, str]],
    temperature: float, max_tokens: int,
    json_mode: bool = False,
) -> Optional[str]:
    """
    Hand-rolled HTTP client using urllib so we don't pull in the openai SDK
    just for chat completions. Works with anything that speaks the OpenAI
    /chat/completions schema.
    """
    import urllib.request
    import urllib.error

    url = base_url.rstrip("/") + "/chat/completions"
    payload = {
        "model": model,
        "temperature": temperature,
        "max_tokens": max_tokens,
        "messages": [{"role": "system", "content": system}] + messages,
    }
    if json_mode:
        # Groq, OpenAI, Together all honour this.
        payload["response_format"] = {"type": "json_object"}
    body = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
            # Groq sits behind Cloudflare which blocks the default
            # `Python-urllib/3.x` UA with error code 1010 (HTTP 403).
            # Identify ourselves with a normal-looking UA.
            "User-Agent": "deccan-ai-experts/1.0 (+talent-intelligence)",
            "Accept": "application/json",
        },
        method="POST",
    )
    import re as _re
    import time as _time
    import sys as _sys

    def _do_request():
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8"))

    try:
        data = _do_request()
    except urllib.error.HTTPError as e:
        try:
            err_body = e.read().decode("utf-8")
        except Exception:
            err_body = str(e)
        # 429 = rate limit. Many providers ship a `Please try again in 1.2s`
        # message OR a Retry-After header — back off briefly and retry once.
        if e.code == 429:
            wait = 2.0
            try:
                ra = float(e.headers.get("Retry-After") or 0)
                if ra:
                    wait = ra
            except (TypeError, ValueError):
                pass
            m = _re.search(r"try again in ([\d.]+)s", err_body)
            if m:
                wait = float(m.group(1))
            wait = min(wait + 0.4, 8.0)  # cap retry sleep
            print(f"[llm_client] HTTP 429 — backing off {wait:.1f}s and retrying",
                  file=_sys.stderr)
            _time.sleep(wait)
            try:
                data = _do_request()
            except Exception as e2:
                print(f"[llm_client] retry failed: {e2!r}", file=_sys.stderr)
                return None
        else:
            print(f"[llm_client] HTTP {e.code} from {base_url}: {err_body[:300]}",
                  file=_sys.stderr)
            return None
    try:
        return data["choices"][0]["message"]["content"].strip()
    except (KeyError, IndexError, AttributeError):
        return None


# ---------------------------------------------------------------------------
# Anthropic SDK path
# ---------------------------------------------------------------------------

def _chat_anthropic(
    *, api_key: str, model: str,
    system: str, messages: List[Dict[str, str]],
    temperature: float, max_tokens: int,
) -> Optional[str]:
    try:
        import anthropic  # type: ignore
    except ImportError:
        return None
    client = anthropic.Anthropic(api_key=api_key)
    resp = client.messages.create(
        model=model,
        max_tokens=max_tokens,
        temperature=temperature,
        system=system,
        messages=messages,  # already role/content
    )
    for block in resp.content:
        if getattr(block, "type", "") == "text":
            return block.text.strip()
    return None
