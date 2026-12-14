"""Dispatch one explicit target. Retry and fallback policy lives in the router."""
import socket
import time
from dataclasses import dataclass
from core.config import settings
from services.metrics import record
from services.cooldown import gate, CoolingDown


class ProviderFailure(Exception):
    """A safe failure category, never the raw provider response."""


@dataclass(frozen=True)
class Target:
    provider: str
    model: str


def generation_targets():
    # Only exact matches use a trained scorer. Other targets have their own IDs.
    targets = {}
    if settings.OPENAI_API_KEY:
        targets["gpt_4"] = Target("OpenAI", "gpt-4")
        targets["gpt_3.5_turbo"] = Target("OpenAI", "gpt-3.5-turbo")
    if settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY:
        if settings.FALLBACK_MODEL:
            targets["gemini"] = Target("Gemini", settings.FALLBACK_MODEL)
    if settings.GROQ_API_KEY and settings.GROQ_MODEL:
        targets["groq"] = Target("Groq", settings.GROQ_MODEL)
    if settings.HUGGINGFACE_API_KEY and settings.HF_MODEL:
        targets["huggingface"] = Target("HuggingFace", settings.HF_MODEL)
    return targets


def _answer_text(response):
    content = getattr(response, "content", response)
    blocks = content if isinstance(content, list) else [content]
    parts = []
    for block in blocks:
        if isinstance(block, dict):
            if block.get("type", "text") not in ("text", "output_text") or block.get("thought"):
                continue
            block = block.get("text")
        if isinstance(block, str) and block.strip():
            parts.append(block.strip())
    if not parts:
        raise ProviderFailure("empty_response")
    return "\n".join(parts)


def gemini_sampling(model, temperature):
    """Leave sampling unset for models with fixed defaults."""
    if model.removeprefix("models/") == "gemini-3.5-flash-lite":
        return {}
    return {"temperature": temperature}


def _invoke(target, prompt, temperature, max_tokens):
    options = dict(model=target.model,
                   timeout=settings.PROVIDER_TIMEOUT_SECONDS, max_retries=0)
    if target.provider == "Gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        options.update(gemini_sampling(target.model, temperature))
        client = ChatGoogleGenerativeAI(**options, max_output_tokens=max_tokens,
                                        google_api_key=settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY)
    elif target.provider == "OpenAI":
        from langchain_openai import ChatOpenAI
        client = ChatOpenAI(**options, temperature=temperature, api_key=settings.OPENAI_API_KEY, max_tokens=max_tokens)
    elif target.provider == "Groq":
        from langchain_groq import ChatGroq
        client = ChatGroq(**options, temperature=temperature, groq_api_key=settings.GROQ_API_KEY, max_tokens=max_tokens)
    elif target.provider == "HuggingFace":
        from huggingface_hub import InferenceClient
        client = InferenceClient(model=target.model, token=settings.HUGGINGFACE_API_KEY,
                                 timeout=settings.PROVIDER_TIMEOUT_SECONDS)
        result = client.chat_completion(messages=[{"role": "user", "content": prompt}],
                                        temperature=temperature, max_tokens=max_tokens)
        from types import SimpleNamespace
        return SimpleNamespace(content=result.choices[0].message.content,
                               usage_metadata=getattr(result, "usage", None)), getattr(result, "model", None)
    else:
        raise ProviderFailure("unknown_provider")
    result = client.invoke(prompt)
    info = getattr(result, "response_metadata", {}) or {}
    return result, info.get("model_name") or info.get("model")


def _failure_reason(exc):
    """Unwrap SDK errors, exposing only fixed categories and HTTP status codes."""
    reasons = {400: "invalid_request", 401: "authentication", 403: "permission",
               404: "model_unavailable", 429: "rate_limit", 500: "provider_internal",
               502: "upstream_gateway", 503: "provider_unavailable", 504: "timeout"}
    reason = "provider_error"
    for _ in range(8):
        if exc is None:
            break
        if isinstance(exc, socket.gaierror):
            return "dns_failure"
        if isinstance(exc, TimeoutError) or "timeout" in type(exc).__name__.lower():
            return "timeout"
        if isinstance(exc, ImportError):
            return "missing_dependency"
        if "connect" in type(exc).__name__.lower():
            reason = "connection_failed"
        code = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        if isinstance(code, int) and 400 <= code <= 599:
            message = str(exc).lower()
            category = reasons.get(code, "provider_error")
            if "api_key_invalid" in message or "api key not valid" in message:
                category = "invalid_api_key"
            elif "api_key_service_blocked" in message:
                category = "key_restricted"
            elif "service_disabled" in message:
                category = "api_disabled"
            elif code == 429 and "quota" in message:
                category = "quota_exceeded"
            return f"{category}_http_{code}"
        exc = exc.__cause__ or exc.__context__
    return reason


def execute(target, prompt, temperature, max_tokens):
    start = time.perf_counter()
    response = reported = None
    try:
        with gate.permit(target.provider, _failure_reason):
            try:
                response, reported = _invoke(target, prompt, temperature, max_tokens)
            finally:
                record("generation", target.provider, target.model, start, response, reported)
        text = _answer_text(response)
    except CoolingDown:
        raise ProviderFailure("provider_cooldown") from None
    except ProviderFailure:
        raise
    except Exception as exc:
        raise ProviderFailure(_failure_reason(exc)) from None
    return text, {
        "provider": target.provider,
        "requested_model": target.model,
        "reported_model": reported if isinstance(reported, str) else None,
        "execution_time_sec": round(time.perf_counter() - start, 3),
        "is_simulated": False,
    }
