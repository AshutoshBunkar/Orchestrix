"""Opt-in generation check. Run from app/ with python verify_live.py --live."""
import argparse
import logging
import secrets
import socket
import tempfile

from core.config import settings
from services.llm_executor import generation_targets

HOSTS = {
    "Gemini": "generativelanguage.googleapis.com",
    "Groq": "api.groq.com",
    "OpenAI": "api.openai.com",
    "HuggingFace": "router.huggingface.co",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true", help="Send real prompts. Provider charges may apply.")
    parser.add_argument("--provider", choices=["gemini", "groq", "gpt_4", "gpt_3.5_turbo", "huggingface"])
    parser.add_argument("--gemini-model", help="Override Gemini generation and judge for this process only.")
    args = parser.parse_args()
    if args.gemini_model:
        settings.FALLBACK_MODEL = settings.VALIDATOR_MODEL = args.gemini_model
    targets = generation_targets()
    if args.provider:
        targets = {key: target for key, target in targets.items() if key == args.provider}
    if not targets:
        print("No generation targets configured. Check app/.env.")
        return 1
    ready = []
    for key, target in targets.items():
        host = HOSTS[target.provider]
        try:
            socket.getaddrinfo(host, 443)
        except socket.gaierror as error:
            print(f"{key}: DNS failed for {host} ({error.errno}).")
        else:
            print(f"{key} ({target.model}): DNS resolved for {host}.")
            ready.append(key)
    if not args.live or not ready:
        print("No generation calls made.")
        return int(len(ready) != len(targets))

    logging.disable(logging.CRITICAL)
    from fastapi.testclient import TestClient
    from main import app, get_semantic_cache

    passed = 0
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        settings.QDRANT_STORAGE_PATH = tmp
        with TestClient(app, raise_server_exceptions=False) as client:
            print("Evaluators loaded:", client.get("/api/v1/health").json()["evaluator_models_loaded"])
            for key in ready:
                n = 120 + secrets.randbelow(500)
                prompt = f"Calculate {n} + 13. Reply only with ORCH- followed by the sum, no spaces."
                route = key == "gemini"
                options = ({"force_model": key, "temperature": 0, "max_tokens": 512}
                           if route else {"candidate_models": [key]})
                response = client.post("/api/v1/route" if route else "/api/v1/ask",
                                       json=dict(prompt=prompt, use_cache=False, **options))
                if not response.is_success:
                    detail = response.json().get("detail") if response.status_code in (502, 503) else ""
                    print(key, response.status_code, detail)
                    continue
                data = response.json()
                meta = data["metadata"]
                answer = data.get("response_text", data.get("response", "")).strip()
                ok = (not data["cached"] and meta.get("is_simulated") is False
                      and meta["target"] == key and meta["requested_model"] == targets[key].model
                      and meta["provider"] == targets[key].provider and data["evaluation"]["is_valid"]
                      and answer == f"ORCH-{n+13}")
                print(key, "PASS" if ok else "CHECK FAILED", "requested", meta["requested_model"],
                      "reported", meta.get("reported_model") or "unconfirmed", "seconds", meta["execution_time_sec"])
                passed += int(ok)
            cache = get_semantic_cache()
            if cache.client is not None:
                cache.client.close()
    print(f"{passed}/{len(targets)} live checks passed.")
    return int(passed != len(targets))


if __name__ == "__main__":
    raise SystemExit(main())
