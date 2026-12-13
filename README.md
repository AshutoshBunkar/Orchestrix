# Orchestrix

**Which language model should answer a prompt?** Orchestrix ranks 15 model candidates, routes a request to a provider, and checks the answer before returning it. The dashboard lets you inspect the ranking, compare strategies, and trace retries.

[Quick start](#quick-start) Â· [Benchmark results](#benchmark-results) Â· [Technical guide](docs/TECHNICAL_DEEP_DIVE_GUIDE.md) Â· [API routes](app/api/routes.py)

## Quick start

### Explore the dashboard without API keys

With Python installed, run these commands from a terminal. If you already have a checkout, start from its root and run only the last command.

```sh
git clone https://github.com/AshutoshBunkar/Orchestrix.git
cd Orchestrix
python app/dashboard.py
```

Open [localhost on port 8510](http://127.0.0.1:8510). The dashboard and benchmark log use the [saved results](app/benchmark_results.json). Live comparisons and prompt execution need the API below.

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
| `GET /health` | Check service readiness and provider configuration |
| `POST /cache/clear` | Reset the shared semantic cache |

## Benchmark results

The [saved run](docs/BENCHMARK_EVALUATION_RESULTS.md) covers 32 MT-Bench and 32 MMLU sample prompts. The quality column averages evaluator predictions. The cost factor uses fixed tier weights with a GPT-4 baseline of 1.0. Lower cost factors are preferable.

| Strategy | Mean predicted quality | Mean cost factor |
| --- | ---: | ---: |
| `best_quality` | 7.965 | 0.632 |
| `instruction_focused` | 7.962 | 0.620 |
| `balanced` | 7.958 | 0.545 |
| `cost_optimized` | 7.850 | 0.230 |

In this sample, switching from balanced to cost-optimized reduced the cost factor by 0.315 and the predicted quality score by 0.108. These estimates do not establish actual provider savings or answer accuracy. The benchmark assumes a 650 ms cold baseline and includes fallback cache timings.

To rerun, stop the API so the benchmark can access local Qdrant. From `app/` in the activated environment, run `python benchmark_evaluator.py`. This overwrites the results JSON and Markdown report. Review generated commentary against the new data because some summaries are hardcoded.

## Repository guide

| Path | Contents |
| --- | --- |
| [app/web](app/web) | Dashboard served by [dashboard.py](app/dashboard.py) |
| [app/client.py](app/client.py) | Optional Streamlit client. Run `python -m streamlit run client.py` from `app/` |
| [app/core](app/core) and [app/models](app/models) | Configuration, checkpoint loading, and API schemas |
| [app/processing.ipynb](app/processing.ipynb) | Training workflow and local embedding generation. Training also uses datasets, Matplotlib, and Seaborn |
| [RouterBench_exp](RouterBench_exp) | Earlier regression experiments and their saved artifacts |
| [docs](docs) | Technical notes, benchmark report, and presentation guide |
