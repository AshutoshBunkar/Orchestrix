# Orchestrix

[**Try the live demo**](https://orchestrix-mv15.onrender.com/) · [Quick start](#quick-start) · [Benchmark results](#local-scoring-benchmark) · [Technical guide](docs/TECHNICAL_DEEP_DIVE_GUIDE.md)

Orchestrix routes prompts to language models, checks their answers and caches accepted responses. You can inspect which provider answered, follow retries and compare how different routing strategies balance quality and cost.

## Try it in a minute

1. Open **Ask Orchestrix** in the [live demo](https://orchestrix-mv15.onrender.com/) and ask “Why does binary search need a sorted array?”
2. Expand the routing details below the answer. Send the same prompt again with the same settings to check for a cache hit.
3. Open **Dashboard** and switch strategies to see how the model choices change across 64 saved MT-Bench and MMLU prompts.

**Live generation** uses Gemini and Groq. The **saved benchmark** compares 15 research models using predicted scores and relative costs. The charts describe that fixed dataset. Your prompts contribute to live usage metrics separately.

## Which mode should I use?

| Goal | What to run | What changes |
| --- | --- | --- |
| [Explore the dashboard](#explore-the-dashboard-without-api-keys) | `python app/dashboard.py` | Strategy changes recompute the view over the same saved prompts. |
| [Score a new prompt](#start-the-api) | Start the API with the local encoder available | The router estimates model scores without calling a generation provider. |
| [Ask a question](#live-generation-and-retries) | Run the dashboard and API with a configured provider | The answer, retry history and cache status belong to that request. |
| [Compare providers](#live-benchmark) | Preview with `python app/benchmark_live.py` before enabling live calls | A live run consumes provider quota and writes its own results. |

## Screenshots

These captures show the local dashboard with the API switched off. You can explore the saved results in this mode without provider keys.

### Ask Orchestrix

![Prompt editor with example prompts and expandable model settings](docs/screenshots/ask.png)

### Routing overview

![Balanced strategy showing predicted cost, quality versus GPT-4 and routing by model tier](docs/screenshots/dashboard.png)

## Quick start

Run the dashboard in one terminal. For live requests, leave it running and open a second terminal in the cloned repository. Check [API health](http://127.0.0.1:8000/api/v1/health) before troubleshooting provider settings.

### Explore the dashboard without API keys

With Python installed, run these commands from a terminal. If you already have a checkout, start from its root and run only the last command.

```sh
git clone https://github.com/AshutoshBunkar/Orchestrix.git
cd Orchestrix
python app/dashboard.py
```

Open [localhost on port 8510](http://127.0.0.1:8510). The workspace opens on **Ask Orchestrix**. Use Ctrl+Enter or Cmd+Enter to submit a question. Expand **Model settings** for manual selection. The answer appears first, followed by expandable routing details and scores. For offline exploration, choose **Dashboard** in the sidebar. The dashboard and benchmark log use the [saved results](app/benchmark_results.json). Live comparisons and prompt execution need the API below.

To share a standalone snapshot, run `python app/dashboard.py --export`. Open the generated `app/Orchestrix.html` in a browser. Live features still require a running API.

### Start the API

From the repository root in a second terminal, create a virtual environment. These commands use Windows PowerShell and Python 3.10.

```powershell
py -3.10 -m venv .venv
.\.venv\Scripts\Activate.ps1
cd app
python -m pip install -r requirements.txt
if (!(Test-Path .env)) { Copy-Item .env.example .env }
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

On macOS or Linux, use `python3 -m venv .venv`, then `source .venv/bin/activate`. Inside `app/`, use `test -f .env || cp .env.example .env` for the configuration step.

- **First start** downloads the MiniLM encoder unless already cached. The repository includes the 15 scoring checkpoints. If local encoding fails, the embedding service can send prompts to Hugging Face.
- **Scoring** works without a generation key when the local encoder is available. Check [health](http://127.0.0.1:8000/api/v1/health) and [interactive API docs](http://127.0.0.1:8000/docs).
- **Live answers** require provider credentials. Edit `app/.env` and restart the API. See [the configuration template](app/.env.example). Keep credentials out of Git.
- **Local use** is the default. Keep the API on loopback. It has permissive CORS, a shared cache, and an unauthenticated cache reset endpoint.

### Compare models for one prompt

Run this in PowerShell with the API running. Change `balanced` to `cost_optimized` to see how the ranking changes without generating an answer.

```powershell
$body = @{ prompt = 'Explain binary search with an example.'; strategy = 'balanced' } | ConvertTo-Json
$result = Invoke-RestMethod -Method Post -Uri 'http://127.0.0.1:8000/api/v1/predict-scores' -ContentType 'application/json' -Body $body
$result.top_recommended_model
$result.predictions | Select-Object -First 3
```

## Live generation and retries

Gemini generation and validation default to `gemini-3.5-flash-lite`. This model uses fixed sampling, so the temperature control has no effect on it.

Check `generation_targets` in [health](http://127.0.0.1:8000/api/v1/health) before using an override. This lists configured IDs without testing credentials or provider availability.

| Target ID | Required settings | Generation model |
| --- | --- | --- |
| `gemini` | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | `FALLBACK_MODEL` |
| `groq` | `GROQ_API_KEY` | `GROQ_MODEL` |
| `huggingface` | `HUGGINGFACE_API_KEY` and `HF_MODEL` | Explicit chat repository ID |
| `gpt_4`, `gpt_3.5_turbo` | `OPENAI_API_KEY` | `gpt-4`, `gpt-3.5-turbo` if available on your account |

The 15 research checkpoints are for comparison. Automatic generation first considers configured matches in score order. Among unscored targets, Gemini precedes Groq except under `cost_optimized`, which prefers Groq. Hugging Face comes last. This preference is a heuristic. No trained score or measured price is implied for these targets.

- Set `force_model` on `/route` for one generation target, or `candidate_models` on `/ask` to restrict retries. Each eligible target gets at most one attempt. The retry limit counts additional attempts.
- Both routes apply local checks. With a Gemini key, `/route` can also send the prompt and answer excerpt to the configured Gemini judge, including when another generation target is forced. Judge failure leaves local checks in effect. Use `/ask` for local validation only.
- Inspect `metadata.attempts`, `metadata.requested_model` and `metadata.reported_model`. If the provider omits its model ID, the reported field is null and `selected_model` displays the requested ID. Cached responses retain the original attempts. Old entries without matching routing settings are ignored.
- Unknown target IDs return HTTP 422, missing eligible providers return 503, and exhausted generation attempts return 502. Failures never produce simulated answers.

Run the offline tests from `app/` with `python -m unittest discover -s tests -v`.

## How routing works

1. MiniLM encodes the prompt into a 384-dimensional vector. When caching is enabled, Qdrant can return a previous answer at or above the default cosine similarity threshold of 0.92.
2. On a miss, [the router](app/services/agent_1_router.py) uses TensorFlow evaluators trained on UltraFeedback to estimate candidate quality and token usage. The selected strategy determines the ranking.
3. [The executor](app/services/llm_executor.py) calls a configured provider. [The evaluator](app/services/agent_2_evaluator.py) checks the response and can trigger a retry or fallback.
4. The API returns the result and can store a validated response for reuse. Set `use_cache` to `false` when comparing fresh answers.

| Endpoint under `/api/v1` | Purpose |
| --- | --- |
| `POST /predict-scores` | Rank candidates without generating text |
| `POST /route` | Generate an answer with routing and evaluation details |
| `POST /ask` | Run the retry flow with optional candidate restrictions |
| `GET /models` | Inspect the candidate list |
| `GET /metrics` | Rolling usage, costs, failures, cache hits and latency by model |
| `GET /health` | Check service readiness and provider configuration |
| `POST /cache/clear` | Reset the shared semantic cache |

## Live benchmark

Run these commands from the repository root with the virtual environment activated. The first command previews the test without making API calls. The second sends prompts to configured providers and can incur charges.

```sh
python app/benchmark_live.py
python app/benchmark_live.py --live
```

The default pilot uses the configured Gemini and Groq targets, two fixed questions, and one replay of each successfully cached first request. Each generation can also invoke the Gemini judge, including Groq generations. A replay can miss the cache and generate another answer. The preview shows upper bounds for application attempts. The live process uses a dedicated on-disk cache under `app/runs/` and its own API instance, independent of the dashboard server.

For a larger comparison, preview the following command, then append `--live` to run it.

```sh
python app/benchmark_live.py --targets gemini groq --strategies balanced cost_optimized --limit 8 --replays 1
```

Timestamped Markdown and JSON reports appear in `app/runs/` and stay out of Git. The JSON includes the fixed questions, expected and generated answers, model IDs, settings, rate snapshot and per-call measurements. Scoring trims whitespace. Only weekday and yes/no answers ignore case and one final period. Availability measures answered first requests, accuracy measures correct answers among those returned, and end-to-end success includes failures in its denominator. These eight small probes check specific answers and formatting. They cannot establish general model quality. Cache rates reflect deliberate repetitions. Small samples make tail percentiles unstable.

### Validation and recovery

The default `VALIDATION_MODE=adaptive` checks supported integer arithmetic, sorting, complete graph edge counts and distinct integer counts by direct calculation. An independently verified answer skips the Gemini judge. A mismatch fails validation. Unsupported prompts follow the existing checks. Use `--validation always` for a comparison with the previous judge policy on eligible responses.

HTTP 429 and transient server errors pause a provider across both judge and generation calls in this process. The delay doubles from 5 seconds up to 120 seconds and respects longer Retry-After values. One recovery probe is allowed when the delay expires. Routing can try another eligible provider immediately. Forced generation stays restricted. If the optional judge is unavailable, the API labels the local check and skips caching. A cooldown does not guarantee quota recovery.

The benchmark shuffles questions and interleaves plans within each question. Use the same `--seed 42` for comparable order and adjust `--pause 5` to space first requests in seconds. Each completed request writes an atomic checkpoint. Keep the adjacent cache directory when resuming. A request interrupted before checkpointing may run again. Completed failures remain recorded.

```powershell
# Preview recovery first. Append --live to continue the saved configuration.
python app/benchmark_live.py --resume app/runs/RUN_ID.partial.json
# Recalculate scores locally without changing the original files.
python app/benchmark_live.py --rescore app/runs/RUN_ID.json
```

Replace RUN_ID with the timestamp printed by the runner. Partial cost reports split known generation and judge subtotals and count unpriced calls separately. Rescoring changes scoring only. It cannot measure the effect of new routing or validation policies.

### Reading the live dashboard

Open **Live API usage** on the dashboard and refresh after generating prompts. The API keeps the latest 1,000 generation requests per process in memory. Restarting clears these statistics. Prompt text and answers are excluded from the metrics history. Each successful response also includes `metadata.usage`.

- **Latency** uses nearest-rank p50, p95 and p99 for successful fresh and cached requests separately. Timing includes embedding, routing, validation and storage, excluding server startup and HTTP transport.
- **Usage** includes provider-reported input and output tokens for all generation attempts and optional judge calls. A local cache hit adds zero generation tokens. The hit rate uses successful cache-enabled requests as its denominator.
- **Cost** uses standard text rates in [metrics.py](app/services/metrics.py) from [Google](https://ai.google.dev/gemini-api/docs/pricing) and [Groq](https://console.groq.com/docs/models). Prices apply to the reported model ID when available, otherwise the requested model. Unknown usage or rates yield a null total. The API exposes the known subtotal and unpriced call count separately.
- **Avoided cost** uses the original request estimate on a cache hit. All dollar figures exclude credits, free tiers, provider-side discounts, hosting and embedding costs. Compare with your provider invoice before claiming monetary savings.

## Local scoring benchmark

The [saved run](docs/BENCHMARK_EVALUATION_RESULTS.md) covers 32 MT-Bench and 32 MMLU sample prompts. The quality column averages evaluator predictions. The cost factor uses fixed tier weights with a GPT-4 baseline of 1.0. Lower cost factors are preferable.

| Strategy | Mean predicted quality | Mean cost factor |
| --- | ---: | ---: |
| `best_quality` | 7.965 | 0.632 |
| `instruction_focused` | 7.962 | 0.620 |
| `balanced` | 7.958 | 0.545 |
| `cost_optimized` | 7.850 | 0.230 |

In this sample, switching from balanced to cost-optimized reduced the cost factor by 0.315 and the predicted quality score by 0.108. These estimates do not establish actual provider savings or answer accuracy.

Run `python app/benchmark_evaluator.py` to refresh the local predictions and Markdown report. This requires the MiniLM encoder and all 15 checkpoints. The scoring run does not call generation providers or measure cache latency.

## Repository guide

| Path | Contents |
| --- | --- |
| [app/web](app/web) | Dashboard served by [dashboard.py](app/dashboard.py) |
| [app/client.py](app/client.py) | Optional Streamlit client. Run `python -m streamlit run client.py` from `app/` |
| [app/core](app/core) and [app/models](app/models) | Configuration, checkpoint loading, and API schemas |
| [app/processing.ipynb](app/processing.ipynb) | Training workflow and local embedding generation. Training also uses datasets, Matplotlib, and Seaborn |
| [RouterBench_exp](RouterBench_exp) | Earlier regression experiments and their saved artifacts |
| [docs](docs) | Technical notes, benchmark report, and presentation guide |

## Render Free deployment

The [Blueprint](render.yaml) runs the dashboard and API on one origin with a single Uvicorn worker. Set the two provider secrets in Render. Never commit the local environment file. Only Gemini and Groq generation are included in the compact build.

The build downloads a pinned MiniLM tokenizer and encoder from Hugging Face and checks their SHA-256 hashes. The [NumPy implementation](app/core/light.py) runs the same six transformer layers and 15 evaluator checkpoints without TensorFlow or PyTorch. Local development still uses the original implementations unless PUBLIC_DEMO is enabled.

For a local smoke test, use a separate environment with Python 3.11 and run these commands from the repository root.

```powershell
python -m pip install -r app/requirements-render.txt
python app/download_minilm.py
$env:PUBLIC_DEMO = "true"
$env:OPENBLAS_NUM_THREADS = "1"
Push-Location app
python -m unittest discover -s tests -p test_render.py
Pop-Location
```

The smoke test mocks generation. On Render, check the dashboard, /api/v1/health, and memory graph before sharing the URL. Test a fresh prompt and repeat it in the same browser. The secure session cookie requires HTTPS.

### Public demo limits

- Per IP, up to five generation requests per minute and twenty per UTC day. The service defaults to 100 generation requests per UTC day across all users. Scoring allows twenty requests per minute per IP.
- Two concurrent requests, 16 KiB JSON bodies and a 512-token generation ceiling. Retries and judge calls can consume extra provider quota.
- The in-memory cache holds at most 256 entries, isolated by browser session. The public service disables cache reset and hides API key names. Usage totals are shared.
- Cache entries, metrics and limits reset when the process restarts or sleeps. IP limits are best effort behind proxies. Use provider-side quotas and unbilled accounts to bound spending. The application limits alone cannot guarantee zero charges.

## Branches

| Branch | Purpose |
| --- | --- |
| `main` | Start here for the current code, documentation and new work. |
| `deploy/render` | Render deploys from this branch. Merge tested changes from `main` here when ready to release. |
| `From-Ashutosh` | Earlier development snapshot retained for reference. |
