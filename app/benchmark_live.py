"""Run controlled, opt-in generation benchmarks in a fresh process."""
import argparse
from datetime import datetime, timezone
import hashlib
import json
import logging
from pathlib import Path
import random
import time
import math

from services import metrics
from services.llm_executor import generation_targets
from core.config import settings
from models.schemas import RoutingStrategy

# Original, closed-answer probes. Never pass the expected answer to the model.
CASES = [
    ("arithmetic", "What is 37 times 19? Give just the integer.", "703"),
    ("code", "In Python, what does len(set([1,1,2,3,3])) return? Give just the integer.", "3"),
    ("logic", "Every raven is black. A bird is black. Must it be a raven? Answer yes or no.", "no"),
    ("extraction", "Order BX-704 shipped via rail. Return only the order ID.", "BX-704"),
    ("science", "Give only the chemical symbol for potassium.", "K"),
    ("graphs", "How many undirected edges are in a complete graph with 9 vertices? Give just the integer.", "36"),
    ("sorting", "Sort 17, 4, 9 in ascending numeric order. Use commas and no spaces.", "4,9,17"),
    ("language", "Translate the Spanish word lunes into English. Return just the weekday.", "Monday"),
]


def matches(category, answer, expected):
    answer = answer.strip()
    if category in {"logic", "language"}:
        return answer.removesuffix(".").casefold() == expected.casefold()
    return answer == expected


def save(path, data):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(data, indent=2), encoding="utf8")
    temp.replace(path)


def run_cases(client, plans, cases, replays, *, seed=42, pause=0, prior=None, checkpoint=None):
    rows = list(prior or [])
    done = {(r["plan"], r["category"], r["repeat"]): r for r in rows}
    rng = random.Random(seed)
    order = list(cases)
    rng.shuffle(order)
    for category, prompt, expected in order:
        # Interleave plans by question so no strategy always gets the first quota window.
        for label, options in rng.sample(plans, len(plans)):
            for repeat in range(replays + 1):
                key = label, category, repeat
                if key in done:
                    row = done[key]
                else:
                    if rows and not repeat and pause:
                        time.sleep(pause)
                    previous = metrics.history[-1] if metrics.history else None
                    response = client.post("/api/v1/route", json={
                        "prompt": prompt, "temperature": 0, "max_tokens": 512, "use_cache": True, **options})
                    if not metrics.history or metrics.history[-1] is previous:
                        raise RuntimeError(f"Missing request metrics for HTTP {response.status_code}")
                    row = dict(metrics.history[-1], plan=label, category=category, repeat=repeat,
                               http_status=response.status_code, expected=expected, correct=False)
                    if response.is_success:
                        data = response.json()
                        meta = data["metadata"]
                        answer = data["response_text"].strip()
                        row.update(answer=answer, model=data["selected_model"], attempts=meta["attempts"],
                                   validation=meta["validation"], stored=meta["cache_stored"],
                                   correct=matches(category, answer, expected))
                    elif response.status_code in (502, 503):
                        row["error"] = response.json()["detail"]
                    rows.append(row)
                    if checkpoint:
                        checkpoint(rows)
                    print(label, category, repeat, response.status_code,
                          "hit" if row["cached"] else "miss", row["latency_ms"], "ms", flush=True)
                if not row["success"] or not (row["cached"] or row["stored"]):
                    break
    return rows


def report(rows, config):
    summaries = {}
    rows = [dict(r, correct=r["success"] and matches(r["category"], r["answer"], r["expected"])) for r in rows]
    lines = ["# Orchestrix benchmark", "", config["utc"], "",
             "Availability counts successful first requests. Accuracy counts correct answers among those successes. "
             "The final period and case are optional for yes/no and weekday responses only.", "",
             "| Plan | Available | Correct / answered | Correct / requested | Cache hits / eligible | Fresh p50 ms | Hit p50 ms |",
             "|---|---:|---:|---:|---:|---:|---:|"]
    costs = ["", "## Token costs", "",
             "| Plan | Generation calls | Judge calls | Known generation USD | Known judge USD | Unpriced calls | Total USD | Avoided USD |",
             "|---|---:|---:|---:|---:|---:|---:|---:|"]
    def value(n):
        return "n/a" if n is None else str(n)
    for name in dict.fromkeys(r["plan"] for r in rows):
        group = [r for r in rows if r["plan"] == name]
        first = [r for r in group if not r["repeat"]]
        n = len(first)
        answered = sum(r["success"] for r in first)
        correct = sum(r["correct"] for r in first)
        s = metrics.summarize(group)
        s.update(first_requests=n, answered=answered, correct=correct,
                 availability=answered/n, accuracy=correct/answered if answered else None,
                 end_to_end=correct/n)
        summaries[name] = s
        lines.append(f"| {name} | {answered}/{n} | {correct}/{answered} | {correct}/{n} | "
                     f"{s['cache_hits']}/{s['cache_eligible']} | {value(s['fresh']['p50_ms'])} | {value(s['cached']['p50_ms'])} |")
        gen, judge = s["by_role"]["generation"], s["by_role"]["judge"]
        costs.append(f"| {name} | {gen['calls']} | {judge['calls']} | {gen['known_usd']:.9f} | "
                     f"{judge['known_usd']:.9f} | {s['unpriced_calls']} | {value(s['estimated_usd'])} | {value(s['avoided_usd'])} |")
    lines.extend(costs)
    lines.extend(["", "Known subtotals omit calls without usage or pricing. Unavailable totals appear as n/a. "
                  "Avoided cost uses the original request estimate. All values use list prices.",
                  "", "Request latency excludes startup and pacing. Percentiles include successful requests only. "
                  "Explicit replays measure reuse on this workload. See the JSON for p95, p99, tokens and individual outcomes."])
    return {"config": config, "summary": summaries, "records": rows}, "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Allow billable calls")
    parser.add_argument("--limit", type=int, choices=range(1, len(CASES)+1), default=2)
    parser.add_argument("--replays", type=int, choices=range(4), default=1)
    parser.add_argument("--targets", nargs="*", default=[])
    parser.add_argument("--strategies", nargs="*", choices=[s.value for s in RoutingStrategy], default=[])
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--pause", type=float, default=5, help="Seconds between first requests")
    parser.add_argument("--validation", choices=["adaptive", "always"], default=settings.VALIDATION_MODE)
    parser.add_argument("--resume", type=Path, help="Resume a .partial.json checkpoint")
    parser.add_argument("--rescore", type=Path, help="Recalculate a saved report offline")
    args = parser.parse_args()
    saved = None
    if args.rescore:
        if args.live or args.resume:
            parser.error("--rescore is offline only")
        original = json.loads(args.rescore.read_text("utf8"))
        result, markdown = report(original["records"], original["config"])
        path = args.rescore.with_name(args.rescore.stem + "-rescored.json")
        save(path, result)
        path.with_suffix(".md").write_text(markdown, encoding="utf8")
        print(markdown, path)
        return 0
    runs = Path(__file__).resolve().parent / "runs"
    if args.resume:
        if args.resume.resolve().parent != runs or not args.resume.name.endswith(".partial.json"):
            parser.error("Use a checkpoint from app/runs")
        saved = json.loads(args.resume.read_text("utf8"))
        prior = saved["config"]
        args.targets = [o["force_model"] for _,o in prior["plans"] if "force_model" in o]
        args.strategies = [o["strategy"] for _,o in prior["plans"] if "strategy" in o]
        args.seed, args.pause, args.validation = prior["seed"], prior["pause"], prior["validation"]
        args.limit, args.replays = len(prior["cases"]), prior["replays"]
    if not math.isfinite(args.pause) or args.pause < 0:
        parser.error("--pause requires a finite nonnegative delay")
    settings.VALIDATION_MODE = args.validation
    targets = generation_targets()
    if not (args.targets or args.strategies):
        args.targets = [key for key in ("gemini", "groq") if key in targets]
    if not targets or not (args.targets or args.strategies) or set(args.targets)-targets.keys():
        parser.error("Select configured targets: " + ", ".join(targets))
    plans = [(k, {"force_model": k}) for k in dict.fromkeys(args.targets)]
    plans += [(k, {"strategy": k}) for k in dict.fromkeys(args.strategies)]
    cases = CASES[:args.limit]
    judge = bool(settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY)
    budget = sum(1 if "force_model" in opt else min(len(targets), 1+max(0,settings.MAX_EVALUATOR_RETRIES))
                 for _, opt in plans) * len(cases) * (args.replays+1)
    print("Plans:", ", ".join(k for k,_ in plans), "| Cases:", len(cases), "| Replays:", args.replays)
    print("Maximum generation attempts:", budget, "| Optional judge calls:", budget if judge else 0)
    print("Validation:", args.validation, "| Seed:", args.seed, "| Pause:", args.pause, "s")
    if saved:
        print("Checkpoint records:", len(saved["records"]), "| Bounds above cover the full run.")
    if not args.live:
        print("Preview only. Add --live to allow provider charges.")
        return 0

    logging.disable(logging.CRITICAL)
    from fastapi.testclient import TestClient
    from main import app, get_semantic_cache, get_embedding_service
    now = datetime.now(timezone.utc)
    path = runs / (args.resume.name.removesuffix(".partial.json") if saved else now.strftime("%Y%m%d-%H%M%S-%f"))
    partial = path.with_suffix(".partial.json")
    config = dict(utc=prior["utc"] if saved else now.isoformat(), seed=args.seed, pause=args.pause,
                  validation=args.validation, cases=cases, plans=plans, replays=args.replays,
                  prices_per_million_usd=metrics.PRICES, price_date=metrics.PRICE_DATE, sources=metrics.SOURCES,
                  models={k:v.model for k,v in targets.items()}, judge=settings.VALIDATOR_MODEL if judge else None,
                  threshold=settings.SEMANTIC_CACHE_SIMILARITY_THRESHOLD, encoder=settings.EMBEDDING_MODEL_NAME,
                  max_retries=settings.MAX_EVALUATOR_RETRIES, temperature_requested=0, max_tokens=512,
                  runner_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest())
    runs.mkdir(exist_ok=True)
    settings.QDRANT_STORAGE_PATH = str(path.with_suffix(".cache"))
    with TestClient(app, raise_server_exceptions=False) as client:
        cache = get_semantic_cache()
        try:
            health = client.get("/api/v1/health").json()
            config["evaluators"] = sorted(health["loaded_models"])
            if not cache.client or get_embedding_service().model is None or len(config["evaluators"]) != 15:
                raise SystemExit("Require local MiniLM, 15 evaluators and Qdrant. No generation started.")
            if saved and json.loads(json.dumps(config)) != prior:
                raise SystemExit("Runner, questions or provider configuration changed. Start a new run.")
            def checkpoint(rows):
                save(partial, {"config": config, "records": rows})
            existing = saved["records"] if saved else []
            checkpoint(existing)
            print("Checkpoint:", partial, flush=True)
            rows = run_cases(client, plans, cases, args.replays, seed=args.seed,
                             pause=args.pause, prior=existing, checkpoint=checkpoint)
        finally:
            if cache.client is not None:
                cache.client.close()
    data, markdown = report(rows, config)
    save(path.with_suffix(".json"), data)
    path.with_suffix(".md").write_text(markdown, encoding="utf8")
    partial.unlink()
    print(markdown, path.with_suffix(".json"))
    return int(any(not r["success"] for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
