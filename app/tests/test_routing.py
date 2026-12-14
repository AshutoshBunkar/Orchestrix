"""Offline API regression tests. No model downloads, provider calls or persistent cache."""
import tempfile
import unittest
from unittest.mock import patch
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient
from api import routes
from core.config import settings
from services.semantic_cache import SemanticCacheService
from services.llm_executor import ProviderFailure, _answer_text, _invoke, Target
from models.schemas import ModelScore


class RoutingTests(unittest.TestCase):
    def mock(self, name, **kwargs):
        obj = patch(name, **kwargs)
        self.addCleanup(obj.stop)
        return obj.start()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        config = patch.multiple(settings, GEMINI_API_KEY=None, GOOGLE_API_KEY=None,
                                OPENAI_API_KEY="fake", GROQ_API_KEY="fake", HUGGINGFACE_API_KEY=None,
                                GROQ_MODEL="test-groq", MAX_EVALUATOR_RETRIES=2, QDRANT_STORAGE_PATH=tmp.name)
        config.start()
        self.addCleanup(config.stop)
        self.cache = SemanticCacheService()
        self.addCleanup(self.cache.client.close)
        self.mock("api.routes.get_semantic_cache", return_value=self.cache)
        self.vector = [1.] + [0.] * (settings.EMBEDDING_DIM - 1)
        self.mock("api.routes.get_embedding_service").return_value.embed_text.return_value = self.vector
        self.mock("api.routes.get_agent_1_router").return_value.rank_models.return_value = [
            ModelScore(model_name=k, overall_score=5, fine_grained_score=5, helpfulness=5,
                       honesty=5, instruction_following=5, truthfulness=5, predicted_tokens=10)
            for k in ("alpaca_7b", "gpt_4", "gpt_3.5_turbo")]
        self.answer = ("This is a valid answer.", "provider-version")
        self.invoke = self.mock("services.llm_executor._invoke", return_value=self.answer)
        api = FastAPI()
        api.include_router(routes.router)
        self.client = TestClient(api)
        self.addCleanup(self.client.close)

    def post(self, endpoint="route", **options):
        return self.client.post("/api/v1/" + endpoint, json={"prompt": "Explain search.", **options})

    def test_override_and_cache_isolation(self):
        self.cache.store("old", self.vector, "Legacy simulated text", "fake")
        first = self.post(force_model="groq").json()
        self.assertFalse(first["cached"])
        self.assertEqual(first["selected_model"], "provider-version")
        self.assertEqual(first["metadata"]["requested_model"], "test-groq")
        self.assertFalse(first["metadata"]["scored_target"])
        self.assertTrue(self.post(force_model="groq").json()["cached"])
        self.assertFalse(self.post(force_model="groq", temperature=0).json()["cached"])
        self.assertFalse(self.post().json()["cached"])
        self.assertEqual(self.invoke.call_args.args[0].model, "gpt-4")
        self.assertEqual(self.invoke.call_count, 3)

    def test_strict_failure_no_leak_or_cache(self):
        self.invoke.side_effect = RuntimeError("private-secret")
        r = self.post(force_model="gpt_4")
        self.assertEqual(r.status_code, 502)
        self.assertNotIn("private-secret", r.text)
        self.invoke.side_effect = None
        self.assertFalse(self.post(force_model="gpt_4").json()["cached"])
        self.assertEqual(self.invoke.call_count, 2)

    def test_ask_restricted_retry(self):
        self.invoke.side_effect = [TimeoutError(), self.answer]
        opts = dict(candidate_models=["gpt_4", "groq"], max_retries=1)
        d = self.post("ask", **opts).json()
        self.assertEqual(d["eliminated_models"], ["gpt_4"])
        self.assertEqual(d["metadata"]["provider"], "Groq")
        self.assertEqual(d["metadata"]["attempts"][0]["outcome"], "timeout")
        self.assertTrue(self.post("ask", **opts).json()["cached"])
        self.assertEqual(self.invoke.call_count, 2)

    def test_rejection_and_budget(self):
        self.invoke.side_effect = [("error: invalid", None), (" ", None), self.answer]
        self.assertEqual(self.post("ask", max_retries=1).status_code, 502)
        self.assertEqual(self.invoke.call_count, 2)
        self.assertFalse(self.post("ask", max_retries=1).json()["cached"])

    def test_missing_and_unknown(self):
        self.assertEqual(self.post(force_model="bogus").status_code, 422)
        self.assertEqual(self.post("ask", candidate_models=[]).status_code, 422)
        self.assertEqual(self.post(force_model="alpaca_7b").status_code, 503)
        settings.OPENAI_API_KEY = settings.GROQ_API_KEY = None
        self.assertEqual(self.post().status_code, 503)
        self.invoke.assert_not_called()

    def test_configured_only(self):
        settings.OPENAI_API_KEY = None
        self.invoke.return_value = ("This is an answer.", None)
        d = self.post().json()
        self.assertEqual(d["selected_model"], "test-groq")
        self.assertIsNone(d["metadata"]["reported_model"])
        self.assertEqual(d["metadata"]["recommended_model"], "alpaca_7b")

    def test_short_answer_and_no_unapproved_fallback(self):
        self.invoke.return_value = ("42", None)
        self.assertEqual(self.post("ask", candidate_models=["groq"]).json()["response"], "42")
        self.invoke.side_effect = TimeoutError()
        self.assertEqual(self.post("ask", candidate_models=["groq"], use_cache=False).status_code, 502)
        self.assertEqual(self.invoke.call_count, 2)

    def test_strategy_and_judge_rejection(self):
        settings.OPENAI_API_KEY = None
        settings.GEMINI_API_KEY = "fake"
        self.mock("services.agent_2_evaluator.Agent2Evaluator._init_validator_client")
        self.mock("services.agent_2_evaluator.Agent2Evaluator.validate_response",
                  side_effect=[(False, "rejected"), (True, "accepted")])
        d = self.post(strategy="cost_optimized").json()
        self.assertEqual([a["target"] for a in d["metadata"]["attempts"]], ["groq", "gemini"])
        self.assertTrue(d["metadata"]["fallback_used"])
        self.assertEqual(d["evaluation"]["retry_count"], 1)

    def test_nested_google_error(self):
        inner = RuntimeError("API_KEY_INVALID private-secret")
        inner.code = 400
        outer = RuntimeError("private-secret")
        outer.__cause__ = inner
        self.invoke.side_effect = outer
        response = self.post(force_model="groq")
        self.assertEqual(response.status_code, 502)
        self.assertIn("invalid_api_key_http_400", response.text)
        self.assertNotIn("private-secret", response.text)

    def test_fixed_sampling_for_generation_and_judge(self):
        from services.agent_2_evaluator import Agent2Evaluator
        model = "gemini-3.5-flash-lite"
        settings.GEMINI_API_KEY = "fake"
        factory = self.mock("langchain_google_genai.ChatGoogleGenerativeAI")
        with patch.object(settings, "VALIDATOR_MODEL", model):
            Agent2Evaluator()
        _invoke(Target("Gemini", model), "hello", 0.7, 512)
        self.assertEqual(factory.call_count, 2)
        for call in factory.call_args_list:
            self.assertNotIn("temperature", call.kwargs)
        _invoke(Target("Gemini", "custom-model"), "hello", 0.2, 512)
        self.assertEqual(factory.call_args.kwargs["temperature"], 0.2)

    def test_prices_retries_judge_and_cache(self):
        from services import metrics
        with metrics.lock:
            metrics.history.clear()
        settings.OPENAI_API_KEY = None
        settings.GEMINI_API_KEY = "fake"
        settings.GROQ_MODEL = "openai/gpt-oss-20b"
        settings.FALLBACK_MODEL = settings.VALIDATOR_MODEL = "gemini-3.5-flash-lite"
        def reply(content):
            return SimpleNamespace(content=content, usage_metadata={"input_tokens": 100, "output_tokens": 10})
        judge = self.mock("langchain_google_genai.ChatGoogleGenerativeAI")
        judge.return_value.invoke.side_effect = [reply('{"valid":false}'), reply('{"valid":true}')]
        self.invoke.side_effect = [(reply("First answer"), settings.FALLBACK_MODEL),
                                   (reply("Second answer"), settings.GROQ_MODEL)]
        fresh = self.post().json()["metadata"]["usage"]
        self.assertEqual(fresh["input_tokens"], 400)
        self.assertEqual(fresh["output_tokens"], 40)
        self.assertEqual(fresh["estimated_usd"], 0.0001755)
        hit = self.post().json()["metadata"]["usage"]
        self.assertEqual(hit["calls"], [])
        self.assertEqual(hit["estimated_usd"], 0)
        self.assertEqual(hit["avoided_usd"], fresh["estimated_usd"])
        summary = self.client.get("/api/v1/metrics").json()
        self.assertEqual(summary["hit_rate"], 0.5)
        self.assertEqual(summary["judge_calls"], 2)
        self.assertEqual(summary["estimated_usd"], fresh["estimated_usd"])
        self.assertNotIn("Second answer", str(summary))

    def test_unknown_cost_and_percentiles(self):
        from services import metrics
        self.invoke.side_effect = [TimeoutError(), self.answer]
        usage = self.post().json()["metadata"]["usage"]
        self.assertEqual(len(usage["calls"]), 2)
        self.assertIsNone(usage["estimated_usd"])
        self.assertIsNone(usage["input_tokens"])
        self.assertEqual(metrics.latency([{"latency_ms": n} for n in range(1,101)]),
                         {"p50_ms":50, "p95_ms":95, "p99_ms":99})
        self.assertIsNone(metrics.latency([])["p95_ms"])

    def test_live_runner(self):
        from benchmark_live import run_cases, report, CASES
        self.invoke.return_value = ("703", "test-groq")
        rows = run_cases(self.client, [("groq", {"force_model": "groq"})], CASES[:1], 1)
        data, md = report(rows, {"utc": "test"})
        self.assertEqual(data["summary"]["groq"]["correct"], 1)
        self.assertEqual(data["summary"]["groq"]["cache_hits"], 1)
        self.assertEqual(self.invoke.call_count, 1)
        self.assertIn("n/a", md)

    def test_adaptive_validator(self):
        from services.agent_2_evaluator import Agent2Evaluator
        from services.local_checks import solve
        from benchmark_live import CASES, matches
        judge = Agent2Evaluator(use_judge=False)
        judge._validator_client = self.mock("langchain_google_genai.ChatGoogleGenerativeAI")
        for category, prompt, expected in CASES:
            if category in ("arithmetic", "code", "graphs", "sorting"):
                self.assertEqual(solve(prompt), expected)
                self.assertTrue(judge.validate_response(expected, prompt)[0])
                self.assertFalse(judge.validate_response("incorrect", prompt)[0])
            else:
                self.assertIsNone(solve(prompt))
        self.assertIsNone(solve("Calculate 2 + 3 and explain Python."))
        judge._validator_client.invoke.assert_not_called()
        self.assertTrue(matches("logic", "No.", "no"))
        self.assertFalse(matches("logic", "No. Yes.", "no"))
        self.assertFalse(matches("science", "k", "K"))
        self.assertFalse(matches("arithmetic", "3.1", "3"))

    def test_cooldown_shared_by_judge_and_generation(self):
        from services.cooldown import gate
        self.addCleanup(gate.state.clear)
        settings.GEMINI_API_KEY = "fake"
        settings.OPENAI_API_KEY = None
        judge = self.mock("langchain_google_genai.ChatGoogleGenerativeAI")
        limited = RuntimeError("quota")
        limited.status_code = 429
        self.invoke.side_effect = [limited, self.answer]
        d = self.post().json()
        self.assertEqual(d["metadata"]["validation"], "judge_cooldown")
        self.assertFalse(d["metadata"]["cache_stored"])
        judge.return_value.invoke.assert_not_called()
        blocked = self.post(force_model="gemini")
        self.assertIn("provider_cooldown", blocked.text)
        self.assertEqual(self.invoke.call_count, 2)

    def test_resume_skips_completed_requests(self):
        from benchmark_live import run_cases, CASES
        self.invoke.return_value = ("703", "test-groq")
        plans = [("groq", {"force_model": "groq"})]
        saved = []
        def stop(rows):
            saved.extend(rows)
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            run_cases(self.client, plans, CASES[:1], 1, checkpoint=stop)
        rows = run_cases(self.client, plans, CASES[:1], 1, prior=saved)
        self.assertEqual(len(rows), 2)
        self.assertTrue(rows[-1]["cached"])
        self.assertEqual(self.invoke.call_count, 1)

    def test_backoff_and_probe(self):
        from services.cooldown import ProviderGate, CoolingDown
        from services.llm_executor import _failure_reason
        gate = ProviderGate()
        limited = RuntimeError()
        limited.status_code = 429
        limited.response = SimpleNamespace(headers={"Retry-After": "8"})
        with patch("services.cooldown.time.monotonic", return_value=100) as clock:
            for start, delay in [(100, 8), (108, 10)]:
                clock.return_value = start
                with self.assertRaises(RuntimeError), gate.permit("test", _failure_reason):
                    raise limited
                self.assertEqual(gate.state["test"][1], start + delay)
                with self.assertRaises(CoolingDown), gate.permit("test", _failure_reason):
                    self.fail()
            clock.return_value = 118
            with gate.permit("test", _failure_reason):
                with self.assertRaises(CoolingDown), gate.permit("test", _failure_reason):
                    self.fail()
            self.assertFalse(gate.state)

    def test_text_blocks(self):
        blocks = [{"type": "reasoning", "text": "private"}, {"type": "text", "text": "answer"}]
        self.assertEqual(_answer_text(SimpleNamespace(content=blocks)), "answer")
        with self.assertRaises(ProviderFailure):
            _answer_text("  ")
