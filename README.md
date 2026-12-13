# Orchestrix

An experimental multi-agent LLM router with model scoring, semantic caching and response evaluation. The application directory and dashboard still use the original UltraChat name.

## Explore the dashboard

Open `UltraChat/UltraChat.html` directly, or run the following from the repository root with Python 3.

```sh
python UltraChat/dashboard.py
```

Visit http://127.0.0.1:8510. The dashboard compares four routing strategies on 64 saved MT-Bench and MMLU prompts. Quality and cost are predictions, not live billing or measured provider performance.

## Live requests

From `UltraChat`, install the dependencies in a virtual environment, copy `.env.example` to `.env` and configure the providers you use. Keep credentials local.

```sh
python -m pip install -r requirements.txt
python -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The first startup may download the embedding model. Check the API status in the sidebar before generating responses. The original Streamlit client is available via `streamlit run client.py`.

## Project history

Continues the [team BTP project](https://github.com/Pranav-789/BTP_PROJECT_5th_semester) from the From-Ashutosh working tree at `0d66a3d`, including local dashboard and client changes. The generated training embedding array is omitted. Model weights are included for inference.
