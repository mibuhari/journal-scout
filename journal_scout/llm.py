"""Language-model configuration, read from a .env file.

Pick a provider and model in .env (see .env.example):

    JSCOUT_LLM_PROVIDER=gemini
    JSCOUT_LLM_MODEL=gemini-2.5-flash
    GEMINI_API_KEY=...

or give a full LiteLLM id directly:  JSCOUT_LM=ollama_chat/llama3.1

Every provider goes through DSPy's `dspy.LM`, which uses LiteLLM underneath,
so any LiteLLM-supported provider works; the table below just fills in the
right prefix, base URL and key for the common ones.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass

import dspy


@dataclass(frozen=True)
class Provider:
    key: str
    label: str
    prefix: str                  # LiteLLM prefix
    key_env: str | None = None   # env var holding the API key
    base_env: str | None = None  # env var holding a base URL
    default_base: str | None = None
    extra_env: tuple[str, ...] = ()


PROVIDERS: dict[str, Provider] = {p.key: p for p in [
    Provider("openai", "OpenAI", "openai", "OPENAI_API_KEY", "OPENAI_API_BASE"),
    Provider("gemini", "Google Gemini (AI Studio)", "gemini", "GEMINI_API_KEY"),
    Provider("anthropic", "Anthropic", "anthropic", "ANTHROPIC_API_KEY"),
    Provider("ollama", "Ollama (local)", "ollama_chat", None, "OLLAMA_API_BASE", "http://localhost:11434"),
    Provider("openrouter", "OpenRouter", "openrouter", "OPENROUTER_API_KEY"),
    Provider("groq", "Groq", "groq", "GROQ_API_KEY"),
    Provider("mistral", "Mistral", "mistral", "MISTRAL_API_KEY"),
    Provider("deepseek", "DeepSeek", "deepseek", "DEEPSEEK_API_KEY"),
    Provider("azure", "Azure OpenAI", "azure", "AZURE_API_KEY", "AZURE_API_BASE", extra_env=("AZURE_API_VERSION",)),
    # LM Studio, vLLM, llama.cpp server, LocalAI, or any other OpenAI-compatible endpoint
    Provider("openai_compatible", "OpenAI-compatible server", "openai", "OPENAI_COMPATIBLE_API_KEY",
             "OPENAI_COMPATIBLE_BASE_URL", "http://localhost:1234/v1"),
]}
PREFIX_TO_PROVIDER = {"ollama": "ollama", "ollama_chat": "ollama", **{p.prefix: p.key for p in PROVIDERS.values()
                                                                    if p.key != "openai_compatible"}}


def load_env(path: str | None = None) -> str | None:
    """Load .env from `path`, else JSCOUT_ENV_FILE, else the nearest .env from the current folder upward.
    Values already set in the real environment win. Returns the file used (or None)."""
    from dotenv import find_dotenv, load_dotenv
    path = path or os.environ.get("JSCOUT_ENV_FILE") or find_dotenv(usecwd=True)
    if path and os.path.exists(path):
        load_dotenv(path, override=False)
        return path
    return None


def has_credentials(key: str) -> bool:
    p = PROVIDERS[key]
    if key == "ollama":
        return True  # needs a running server, not a key; see ollama_models()
    if key == "openai_compatible":
        return bool(os.environ.get(p.base_env))
    if key == "azure":
        return bool(os.environ.get(p.key_env) and os.environ.get(p.base_env))
    return bool(p.key_env and os.environ.get(p.key_env))


def configured_providers() -> list[str]:
    return [k for k in PROVIDERS if has_credentials(k)]


def ollama_models(timeout: float = 1.5, base: str | None = None) -> list[str]:
    """Models installed in the Ollama server ([] if it isn't reachable)."""
    import httpx
    base = ollama_root(base)
    try:
        r = httpx.get(f"{base}/api/tags", timeout=timeout)
        return sorted(m["name"] for m in r.json().get("models", []))
    except Exception:
        return []


def _dspy_native_engine() -> bool:
    """DSPy >= 3.5 ships its own provider layer (lm15) instead of LiteLLM; it reaches Ollama through
    Ollama's OpenAI-compatible endpoint, which lives under /v1. Older DSPy (LiteLLM) wants the bare host."""
    try:
        import dspy._vendor.lm15  # noqa: F401
        return True
    except Exception:
        return False


def normalize_url(url: str, default_port: int | None = None) -> str:
    """'192.168.1.20' -> 'http://192.168.1.20:11434'; keeps scheme/port if given; drops trailing '/'."""
    u = (url or "").strip().rstrip("/")
    if not u:
        return u
    had_scheme = bool(re.match(r"^https?://", u, re.I))
    if not had_scheme:
        u = "http://" + u
    host_part = re.sub(r"^https?://", "", u, flags=re.I).split("/", 1)[0]
    # add the default port only for a bare address ("192.168.1.20"); a full URL is taken as written
    if default_port and not had_scheme and ":" not in host_part.split("]")[-1]:
        scheme, rest = u.split("://", 1)
        h, _, path = rest.partition("/")
        u = f"{scheme}://{h}:{default_port}" + (f"/{path}" if path else "")
    return u


def ollama_root(base: str | None = None) -> str:
    """http://host:11434 for the given address, or OLLAMA_API_BASE, however it was written
    (bare IP or host name, trailing /, ending in /v1 or /api)."""
    raw = base or os.environ.get("OLLAMA_API_BASE") or PROVIDERS["ollama"].default_base
    root = normalize_url(raw, default_port=11434)
    for suffix in ("/v1", "/api"):
        if root.endswith(suffix):
            root = root[: -len(suffix)]
    return root


def lm_id(provider: str | None = None, model: str | None = None) -> str:
    """Resolve the LiteLLM model id from arguments or .env."""
    if not provider and not model and os.environ.get("JSCOUT_LM"):
        return os.environ["JSCOUT_LM"]
    provider = provider or os.environ.get("JSCOUT_LLM_PROVIDER", "openai")
    model = model or os.environ.get("JSCOUT_LLM_MODEL")
    if provider not in PROVIDERS:
        raise ValueError(f"unknown provider {provider!r}; choose from {', '.join(PROVIDERS)}")
    if not model:
        raise ValueError("set JSCOUT_LLM_MODEL in .env (or pass a model name)")
    return f"{PROVIDERS[provider].prefix}/{model}"


def provider_of(model_id: str, hint: str | None = None) -> str | None:
    if hint:
        return hint
    if os.environ.get("JSCOUT_LLM_PROVIDER") == "openai_compatible" and model_id.startswith("openai/"):
        return "openai_compatible"
    return PREFIX_TO_PROVIDER.get(model_id.split("/", 1)[0])


def build_lm(model_id: str | None = None, *, provider: str | None = None, temperature: float | None = None,
             max_tokens: int | None = None, api_base: str | None = None, **kw) -> dspy.LM:
    """Create a dspy.LM with the base URL / key the provider needs, taken from .env.
    `api_base` overrides the server address (e.g. Ollama on another machine: '192.168.1.20')."""
    model_id = model_id or lm_id()
    prov = PROVIDERS.get(provider_of(model_id, provider) or "")
    args = dict(
        temperature=float(os.environ.get("JSCOUT_LM_TEMPERATURE", 0.0)) if temperature is None else temperature,
        max_tokens=int(os.environ.get("JSCOUT_LM_MAX_TOKENS", 4000)) if max_tokens is None else max_tokens,
        num_retries=int(os.environ.get("JSCOUT_LM_RETRIES", 3)),
    )
    if prov:
        if prov.key == "ollama":
            args["api_base"] = ollama_root(api_base) + ("/v1" if _dspy_native_engine() else "")
        elif api_base:
            args["api_base"] = normalize_url(api_base)
        elif prov.base_env and (base := os.environ.get(prov.base_env) or prov.default_base):
            args["api_base"] = base.strip().rstrip("/")
        if prov.key_env and (k := os.environ.get(prov.key_env)):
            args["api_key"] = k
        elif prov.key == "openai_compatible":
            args["api_key"] = "not-needed"  # local servers usually ignore it, but the client wants one
        if prov.key == "azure" and os.environ.get("AZURE_API_VERSION"):
            args["api_version"] = os.environ["AZURE_API_VERSION"]
    args.update(kw)
    return dspy.LM(model_id, **args)


def prompt_lm() -> dspy.LM | None:
    """Optional stronger model for DSPy optimizers (instruction proposals / GEPA reflection)."""
    mid = os.environ.get("JSCOUT_PROMPT_LM")
    return build_lm(mid, temperature=1.0, max_tokens=8000) if mid else None


def test_lm(lm: dspy.LM) -> str:
    """One tiny call; returns the reply or raises with a message that says what to fix."""
    if lm.model.split("/", 1)[0] in ("ollama", "ollama_chat"):
        name = lm.model.split("/", 1)[1]
        root = ollama_root(lm.kwargs.get("api_base"))
        installed = ollama_models(base=root)
        if not installed:
            remote = not re.search(r"//(localhost|127\.0\.0\.1)[:/]", root + "/")
            raise RuntimeError(
                f"Ollama isn't answering at {root}. "
                + ("On that machine, Ollama must listen on the network (set OLLAMA_HOST=0.0.0.0 and restart Ollama) "
                   "and its firewall must allow port 11434." if remote else
                   "Start it (`ollama serve` or the Ollama app), or enter the server address in the sidebar / "
                   "OLLAMA_API_BASE in .env."))
        if name not in installed and f"{name}:latest" not in installed:
            raise RuntimeError(f"Model '{name}' isn't installed in Ollama. Installed: {', '.join(installed)}. "
                               f"Run `ollama pull {name}`.")
    out = lm("Reply with the single word: ok")
    return output_text(out).strip()[:80] or "(empty reply)"


def output_text(out) -> str:
    """DSPy 3.5 returns a list whose items are a str, a dict like {"text": ..., "reasoning_content": ...},
    or None; older versions return a list of str. Get the text in all cases."""
    if isinstance(out, list) and not out:
        return ""
    item = out[0] if isinstance(out, list) else out
    if item is None:
        return ""
    if isinstance(item, dict):
        return str(item.get("text") or item.get("content") or item.get("output_text") or "")
    if hasattr(item, "text"):  # an lm15 Response object
        return str(item.text or "")
    return str(item)
