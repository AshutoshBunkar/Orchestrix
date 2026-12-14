import hashlib
import json
import time
from typing import Dict, List

from fastapi import APIRouter, HTTPException, status
from core.config import settings
from core.public import visitor
from services import metrics
from services.local_checks import solve
from core.dl_loader import get_dl_registry
from services.embedding_service import get_embedding_service
from services.semantic_cache import get_semantic_cache
from services.agent_1_router import get_agent_1_router, MODEL_COST_TIERS
from services.llm_executor import execute, generation_targets, ProviderFailure
from services.agent_2_evaluator import Agent2Evaluator
from models.schemas import (
    PromptRequest, RouteResponse, AskRequest, AskResponse, PredictScoresResponse,
    HealthStatusResponse, EvaluationResult, EvaluationStatus,
)

router = APIRouter(prefix="/api/v1", tags=["Orchestrix"])


@router.get("/metrics")
def live_metrics():
    """Rolling generation totals for this process. No prompts or answers."""
    with metrics.lock:
        rows = list(metrics.history)
    return dict(window=metrics.history.maxlen, price_date=metrics.PRICE_DATE,
                sources=metrics.SOURCES, **metrics.summarize(rows))


def _generate(request):
    started = time.perf_counter()
    calls = []
    token = metrics.current_calls.set(calls)
    result = None
    try:
        result = _dispatch(request)
    finally:
        metrics.current_calls.reset(token)
        cached = bool(result and result.cached)
        original = result.metadata.get("original_estimated_usd") if cached else None
        usage = metrics.request_metrics(calls, started, cached, original)
        with metrics.lock:
            metrics.history.append(dict(**usage, success=result is not None, cache_enabled=request.use_cache))
    result.metadata["usage"] = usage
    if isinstance(result, RouteResponse):
        result.latency_ms = usage["latency_ms"]
    return result


def _dispatch(request):
    """Shared policy for generation, strict overrides, validation and cache isolation."""
    started = time.perf_counter()
    ask = isinstance(request, AskRequest)
    targets = generation_targets()
    forced = None if ask else request.force_model
    subset = request.candidate_models if ask else None
    allowed = [forced] if forced is not None else subset
    if allowed is not None:
        for name in allowed:
            if name not in MODEL_COST_TIERS and name not in ("gemini", "groq", "huggingface"):
                raise HTTPException(422, "Unknown target. Check generation_targets in /api/v1/health.")
        targets = {k: v for k, v in targets.items() if k in allowed}
    if not targets:
        raise HTTPException(503, "No configured provider for this selection. Check generation_targets in /api/v1/health.")

    strategy = settings.DEFAULT_ROUTING_STRATEGY if ask else request.strategy.value
    temperature = 0.7 if ask else request.temperature
    tokens = 1024 if ask else request.max_tokens or 1024
    if settings.PUBLIC_DEMO:
        tokens = min(tokens, 512)
    retries = request.max_retries if ask else settings.MAX_EVALUATOR_RETRIES
    scope = hashlib.sha256(json.dumps([
        visitor.get(), "live-v3", settings.VALIDATION_MODE, bool(settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY), ask, strategy, forced, subset, temperature, tokens, retries,
        solve(request.prompt) if settings.VALIDATION_MODE == "adaptive" else None,
        settings.VALIDATOR_MODEL, [(k, v.provider, v.model) for k, v in targets.items()]
    ]).encode()).hexdigest()
    try:
        embedding = get_embedding_service().embed_text(request.prompt)
    except Exception:
        raise HTTPException(503, "Prompt encoder unavailable. Check the local MiniLM installation.") from None
    cache = get_semantic_cache() if request.use_cache else None
    ranked = []

    def result(text, meta, evaluation, reasoning, similarity=None):
        cached = similarity is not None
        common = dict(prompt=request.prompt, selected_model=meta["reported_model"] or meta["requested_model"],
                      cached=cached, evaluation=evaluation, metadata={**meta, "cache_hit": cached})
        if ask:
            return AskResponse(**common, response=text, retries=evaluation.retry_count,
                               eliminated_models=[] if cached else [a["target"] for a in meta["attempts"][:-1]],
                               similarity_score=similarity)
        return RouteResponse(**common, response_text=text, routing_reasoning=reasoning,
                             model_predictions=ranked, latency_ms=round((time.perf_counter()-started)*1000, 2))

    if cache:
        hit = cache.lookup(embedding, scope=scope)
        if hit:
            payload, similarity = hit
            meta = payload.get("metadata") or {}
            target = targets.get(meta.get("target"))
            if (target and meta.get("scope") == scope and meta.get("is_simulated") is False
                    and meta.get("provider") == target.provider and meta.get("requested_model") == target.model
                    and "reported_model" in meta and payload.get("response_text")):
                evaluation = EvaluationResult(status=EvaluationStatus.PASSED, is_valid=True,
                                              evaluation_notes="Previously validated response.")
                return result(payload["response_text"], {**meta, "similarity": similarity}, evaluation,
                              f"Cache hit with similarity {similarity:.4f}.", similarity)

    ranked = get_agent_1_router().rank_models(prompt_embedding=embedding, strategy=strategy)
    order = [m.model_name for m in ranked if m.model_name in targets]
    # Unscored provider targets never inherit a research candidate's predictions.
    preference = ["groq", "gemini"] if strategy == "cost_optimized" else ["gemini", "groq"]
    for key in preference + list(targets):
        if key in targets and key not in order:
            order.append(key)
    evaluator = Agent2Evaluator(use_judge=not ask)
    attempts = []
    for key in order[:1 + max(0, retries)]:
        target = targets[key]
        attempt = {"target": key, "provider": target.provider, "model": target.model}
        attempts.append(attempt)
        try:
            text, meta = execute(target, request.prompt, temperature, tokens)
        except ProviderFailure as exc:
            attempt["outcome"] = str(exc)
            continue
        valid, notes = evaluator.validate_response(text, request.prompt, meta["reported_model"] or target.model)
        attempt["validation"] = evaluator.method
        if not valid:
            attempt["outcome"] = "validation_failed"
            continue
        attempt["outcome"] = "accepted"
        recommended = ranked[0].model_name if ranked else None
        meta.update(scope=scope, target=key, attempts=attempts, strategy=strategy,
                    recommended_model=recommended, fallback_used=len(attempts) > 1,
                    scored_target=any(m.model_name == key for m in ranked))
        evaluation = EvaluationResult(
            status=EvaluationStatus.PASSED if len(attempts) == 1 else EvaluationStatus.REMEDIATED_FALLBACK,
            is_valid=True, evaluation_notes=notes, retry_count=len(attempts)-1)
        if forced:
            reasoning = f"Explicit override: {key}."
        elif meta["scored_target"]:
            reasoning = f"Ranked configured candidates using {strategy}."
        else:
            reasoning = f"Using configured {target.provider} target. No trained score for this model."
        if len(attempts) > 1:
            reasoning += " Earlier attempts failed: " + ", ".join(
                f"{a['target']} ({a['outcome']})" for a in attempts[:-1])
        meta["validation"] = evaluator.method
        meta["cache_stored"] = False
        if cache and evaluator.method not in ("judge_cooldown", "judge_unavailable"):
            meta["original_estimated_usd"] = metrics.total(metrics.current_calls.get(), "estimated_usd")
            meta["cache_stored"] = cache.store(request.prompt, embedding, text, meta["reported_model"] or target.model, metadata=meta)
        return result(text, meta, evaluation, reasoning)

    failures = ", ".join(f"{a['target']} ({a['outcome']})" for a in attempts)
    raise HTTPException(502, f"No provider returned an accepted answer. {failures}")


@router.post("/ask", response_model=AskResponse)
def ask_endpoint(request: AskRequest):
    """Retry within the requested candidates, with local response checks."""
    return _generate(request)


@router.post("/route", response_model=RouteResponse)
def route_prompt(request: PromptRequest):
    """Rank candidates and validate generation. A forced target cannot fail over."""
    return _generate(request)


@router.post("/predict-scores", response_model=PredictScoresResponse, summary="Predict DL evaluator scores across 15 models")
def predict_scores(request: PromptRequest):
    """
    Evaluates a prompt against all 15 neural evaluator models without triggering LLM execution.
    Provides predicted metrics (Helpfulness, Honesty, Instruction Following, Truthfulness, Overall, Tokens).
    """
    embedder = get_embedding_service()
    router_agent = get_agent_1_router()

    prompt_emb = embedder.embed_text(request.prompt)
    ranked = router_agent.rank_models(
        prompt_embedding=prompt_emb,
        strategy=request.strategy.value if hasattr(request.strategy, "value") else str(request.strategy)
    )

    top_model = ranked[0].model_name if ranked else "unknown"

    return PredictScoresResponse(
        prompt=request.prompt,
        total_models_evaluated=len(ranked),
        predictions=ranked,
        top_recommended_model=top_model,
        strategy_used=request.strategy.value if hasattr(request.strategy, "value") else str(request.strategy)
    )


@router.get("/models", summary="List all 15 deep learning evaluator models")
async def list_models() -> Dict[str, List[str]]:
    """Returns the names of all models with loaded neural evaluator weights."""
    registry = get_dl_registry()
    if not registry.is_loaded:
        registry.load_all_weights()
    return {"loaded_models": list(registry.models.keys())}


@router.post("/cache/clear", summary="Clear Qdrant semantic vector cache")
async def clear_cache():
    """Resets the Qdrant semantic cache collection."""
    if settings.PUBLIC_DEMO:
        raise HTTPException(403, "Cache reset disabled")
    cache = get_semantic_cache()
    success = cache.clear()
    if not success:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail="Failed to clear semantic cache or vector DB not connected."
        )
    return {"message": "Semantic cache successfully reset."}


@router.get("/health", response_model=HealthStatusResponse, summary="System health and status")
async def health_check():
    """Returns status of evaluator models, Qdrant cache, and active LLM API keys."""
    registry = get_dl_registry()
    cache = get_semantic_cache()

    available_keys = []
    if settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY:
        available_keys.append("GEMINI_API_KEY")
    if settings.OPENAI_API_KEY:
        available_keys.append("OPENAI_API_KEY")
    if settings.GROQ_API_KEY:
        available_keys.append("GROQ_API_KEY")
    if settings.HUGGINGFACE_API_KEY:
        available_keys.append("HUGGINGFACE_API_KEY")

    return HealthStatusResponse(
        status="healthy",
        app_version=settings.APP_VERSION,
        evaluator_models_loaded=len(registry.models),
        loaded_models=list(registry.models.keys()),
        vector_cache_active=cache.client is not None,
        generation_targets={k: v.model for k, v in generation_targets().items()},
        available_api_keys=[] if settings.PUBLIC_DEMO else available_keys
    )
