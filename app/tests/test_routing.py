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
from services.llm_executor import ProviderFailure, _answer_text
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

    def test_text_blocks(self):
        blocks = [{"type": "reasoning", "text": "private"}, {"type": "text", "text": "answer"}]
        self.assertEqual(_answer_text(SimpleNamespace(content=blocks)), "answer")
        with self.assertRaises(ProviderFailure):
            _answer_text("  ")
