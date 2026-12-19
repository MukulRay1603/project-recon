"""Shared LLM client settings and factory.

Every agent gets its chat model from `get_chat_model()`, so the provider and
model are set in one place through environment variables:

    RECON_LLM_PROVIDER  groq (default) | ollama | openai
    RECON_LLM_MODEL     model id; defaults per provider (see DEFAULT_MODELS)
    RECON_LLM_BASE_URL  base URL for ollama or an OpenAI-compatible server

All three options can run at no cost: Groq has a free API tier, Ollama runs a
local model with no key, and "openai" covers any OpenAI-compatible endpoint
(for example a free-tier provider or a local server).

Every client gets an explicit per-request timeout and a bounded number of
retries, so a hung request degrades one step instead of stalling a run.
"""
import os

LLM_TIMEOUT_S = float(os.environ.get("RECON_LLM_TIMEOUT_S", "30"))
LLM_MAX_RETRIES = int(os.environ.get("RECON_LLM_MAX_RETRIES", "2"))
# gpt-oss models think before they answer. "low" cut a planner call on Groq
# from 292 to 89 output tokens and from 0.4-1.5 s to 0.3 s (measured
# 2026-12-19). The synthesizer asks for "medium", since the answer is the product.
REASONING_EFFORT = os.environ.get("RECON_REASONING_EFFORT", "low").strip().lower()


def _effort(model: str, effort: str | None) -> str | None:
    effort = (effort or REASONING_EFFORT or "").lower()
    if "gpt-oss" not in model.lower() or effort not in ("low", "medium", "high"):
        return None
    return effort

SUPPORTED_PROVIDERS = ("groq", "ollama", "openai")

DEFAULT_MODELS = {
    # llama-3.3-70b-versatile, used for the original evaluation, was retired
    # by Groq on 2026-08-16. gpt-oss-120b is Groq's suggested replacement.
    "groq": "openai/gpt-oss-120b",
    "ollama": "qwen3:4b",
    "openai": "",  # no default: set RECON_LLM_MODEL for your endpoint
}


class LLMConfigError(RuntimeError):
    """Raised when the LLM provider is misconfigured (unknown name, missing key)."""


def provider() -> str:
    name = os.environ.get("RECON_LLM_PROVIDER", "groq").strip().lower()
    if name not in SUPPORTED_PROVIDERS:
        raise LLMConfigError(
            f"RECON_LLM_PROVIDER={name!r} is not supported; use one of {', '.join(SUPPORTED_PROVIDERS)}"
        )
    return name


def model_name() -> str:
    return os.environ.get("RECON_LLM_MODEL") or DEFAULT_MODELS[provider()]


def llm_configured() -> bool:
    """True when the selected provider has what it needs to make a call.

    Only checks configuration (keys present), never makes a network call and
    never returns the key itself.
    """
    try:
        name = provider()
    except LLMConfigError:
        return False
    if name == "groq":
        return bool(os.environ.get("GROQ_API_KEY"))
    if name == "openai":
        return bool(os.environ.get("OPENAI_API_KEY") and model_name())
    return True  # ollama needs no key


def missing_config_hint() -> str:
    try:
        name = provider()
    except LLMConfigError as e:
        return str(e)
    if name == "groq":
        return "Set GROQ_API_KEY (free at console.groq.com) or use RECON_LLM_PROVIDER=ollama for a local model."
    if name == "openai":
        return "Set OPENAI_API_KEY, RECON_LLM_MODEL and RECON_LLM_BASE_URL for your OpenAI-compatible endpoint."
    return ""


def _callbacks() -> list:
    # Token usage per pipeline step (src/tracing.py); local only.
    from src.tracing import USAGE_CALLBACK

    return [USAGE_CALLBACK]


def get_chat_model(temperature: float = 0.1, effort: str | None = None):
    """Return a LangChain chat model for the configured provider.
    `effort` sets the reasoning effort of gpt-oss models (low, medium, high)."""
    name = provider()
    model = model_name()
    if name == "groq":
        from langchain_groq import ChatGroq

        return ChatGroq(model=model, temperature=temperature, callbacks=_callbacks(),
                        timeout=LLM_TIMEOUT_S, max_retries=LLM_MAX_RETRIES,
                        reasoning_effort=_effort(model, effort))
    if name == "ollama":
        try:
            from langchain_ollama import ChatOllama
        except ImportError as e:
            raise LLMConfigError("Install langchain-ollama to use RECON_LLM_PROVIDER=ollama") from e
        # reasoning=False keeps "thinking" text out of the reply, since the
        # agents parse the reply as a list or JSON.
        kwargs = {"model": model, "temperature": temperature, "reasoning": False,
                  "callbacks": _callbacks()}
        if os.environ.get("RECON_LLM_BASE_URL"):
            kwargs["base_url"] = os.environ["RECON_LLM_BASE_URL"]
        return ChatOllama(**kwargs)
    try:
        from langchain_openai import ChatOpenAI
    except ImportError as e:
        raise LLMConfigError("Install langchain-openai to use RECON_LLM_PROVIDER=openai") from e
    kwargs = {"model": model, "temperature": temperature, "callbacks": _callbacks(),
              "timeout": LLM_TIMEOUT_S, "max_retries": LLM_MAX_RETRIES}
    if os.environ.get("RECON_LLM_BASE_URL"):
        kwargs["base_url"] = os.environ["RECON_LLM_BASE_URL"]
    return ChatOpenAI(**kwargs)
