"""Per-request generation accounting. Never retain prompts or provider response bodies."""
from collections import deque
from contextvars import ContextVar
from math import ceil
from threading import Lock
from time import perf_counter

# Standard text USD per million tokens, excluding account credits and discounts.
PRICES = {
    "Gemini": {"gemini-3.5-flash-lite": [0.30, 2.50]},
    "Groq": {"openai/gpt-oss-20b": [0.075, 0.30]},
}
PRICE_DATE = "2026-12-14"
SOURCES = {"Gemini": "https://ai.google.dev/gemini-api/docs/pricing",
           "Groq": "https://console.groq.com/docs/models"}
current_calls = ContextVar("generation_calls", default=None)
history = deque(maxlen=1000)
lock = Lock()


def usage(response):
    raw = getattr(response, "usage_metadata", None)
    if not raw:
        info = getattr(response, "response_metadata", None) or {}
        raw = info.get("token_usage") or info.get("usage") or {}
    if not isinstance(raw, dict):
        raw = vars(raw) if hasattr(raw, "__dict__") else {}
    def count(name, alternative):
        n = raw.get(name, raw.get(alternative))
        return n if type(n) is int and n >= 0 else None
    return count("input_tokens", "prompt_tokens"), count("output_tokens", "completion_tokens")


def record(role, provider, model, started, response=None, reported=None):
    calls = current_calls.get()
    if calls is None:
        return
    reported = reported if isinstance(reported, str) and reported else None
    rates = PRICES.get(provider, {}).get((reported or model).removeprefix("models/"))
    inputs, outputs = usage(response)
    cost = None
    if rates and inputs is not None and outputs is not None:
        cost = round((inputs * rates[0] + outputs * rates[1]) / 1_000_000, 12)
    calls.append(dict(role=role, provider=provider, model=model, reported_model=reported,
                      input_tokens=inputs, output_tokens=outputs, estimated_usd=cost,
                      latency_ms=round(1000 * (perf_counter()-started), 3)))


def total(rows, key):
    if any(r[key] is None for r in rows):
        return None
    return round(sum(r[key] for r in rows), 12)


def request_metrics(calls, started, cached, original_cost=None):
    return dict(calls=calls, input_tokens=total(calls, "input_tokens"),
                output_tokens=total(calls, "output_tokens"),
                estimated_usd=total(calls, "estimated_usd"),
                avoided_usd=original_cost if cached else 0,
                latency_ms=round(1000*(perf_counter()-started), 3),
                cached=cached, price_date=PRICE_DATE)


def latency(rows):
    values = sorted(r["latency_ms"] for r in rows)
    return {f"p{p}_ms": values[ceil(len(values)*p/100)-1] if values else None for p in (50, 95, 99)}


def summarize(rows):
    ok = [r for r in rows if r["success"]]
    hits = [r for r in ok if r["cached"]]
    fresh = [r for r in ok if not r["cached"]]
    eligible = sum(r["cache_enabled"] for r in ok)
    calls = [call for row in rows for call in row["calls"]]
    by_model = {}
    for call in calls:
        name = call["provider"] + "/" + (call["reported_model"] or call["model"])
        by_model.setdefault(name, []).append(call)
    def costs(items):
        return dict(input_tokens=total(items, "input_tokens"), output_tokens=total(items, "output_tokens"),
                    estimated_usd=total(items, "estimated_usd"),
                    known_usd=round(sum(c["estimated_usd"] or 0 for c in items), 12),
                    unpriced_calls=sum(c["estimated_usd"] is None for c in items))
    by_role = {}
    for role in ("generation", "judge"):
        items = [c for c in calls if c["role"] == role]
        by_role[role] = dict(calls=len(items), **costs(items))
    return dict(by_role=by_role, requests=len(rows), successes=len(ok), failures=len(rows)-len(ok),
                cache_hits=len(hits), cache_eligible=eligible,
                hit_rate=len(hits)/eligible if eligible else None,
                avoided_usd=total(hits, "avoided_usd"), fresh=latency(fresh), cached=latency(hits),
                provider_calls=len(calls), judge_calls=sum(c["role"] == "judge" for c in calls),
                **costs(calls), by_model={k: dict(calls=len(v), **costs(v), **latency(v))
                                        for k, v in by_model.items()})
