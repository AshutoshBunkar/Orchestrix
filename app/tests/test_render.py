"""Run in a separate process with PUBLIC_DEMO=true and MiniLM files installed."""
import sys
import unittest
from unittest.mock import patch
from fastapi.testclient import TestClient
from core.config import settings


@unittest.skipUnless(settings.PUBLIC_DEMO, "Requires lightweight Render configuration")
class RenderTest(unittest.TestCase):
    def test_public_demo(self):
        import main
        from langchain_core.messages import AIMessage
        with patch.multiple(settings, GEMINI_API_KEY="fake", GROQ_API_KEY="fake",
                            OPENAI_API_KEY=None, HUGGINGFACE_API_KEY=None), TestClient(
                            main.app, base_url="https://testserver") as client:
            for path in ["/", "/style.css", "/app.js", "/answer.js", "/results"]:
                self.assertEqual(client.get(path).status_code, 200)
            self.assertEqual(client.get("/.env").status_code, 404)
            self.assertEqual(client.post("/api/v1/cache/clear", json={}).status_code, 403)
            self.assertEqual(client.post("/api/v1/route", json={},
                                         headers={"Origin":"https://example.org"}).status_code, 403)
            scores = client.post("/api/v1/predict-scores", json={"prompt":"binary search"})
            self.assertEqual(scores.json()["total_models_evaluated"], 15)
            with patch("langchain_google_genai.ChatGoogleGenerativeAI.invoke",
                       return_value=AIMessage(content="42")), patch(
                       "langchain_groq.ChatGroq.invoke", return_value=AIMessage(content="42")):
                for i in range(6):
                    if i == 4:
                        client.cookies.clear()
                    result = client.post("/api/v1/route", json={
                        "prompt":"What is 7 times 6?", "force_model":"gemini" if i < 2 else "groq"})
                    self.assertEqual(result.status_code, 429 if i == 5 else 200)
                    if i < 5:
                        self.assertEqual(result.json()["cached"], i in (1,3))
            self.assertFalse({"tensorflow", "torch", "qdrant_client"} & sys.modules.keys())
