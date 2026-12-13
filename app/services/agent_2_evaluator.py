import json
import logging
from typing import Optional, Tuple
from core.config import settings
from services.llm_executor import _answer_text

logger = logging.getLogger(__name__)

BASIC_ERROR_STRINGS = [
    "error:",
    "traceback (most recent call last)",
    "exception:",
    "fatal:",
    "rate limit exceeded",
    "authentication failed",
    "invalid api key",
]

REFUSAL_TRIGGERS = [
    "i cannot assist with that",
    "i am unable to answer",
    "as an ai model, i cannot",
    "i apologize, but i cannot",
]


def is_response_acceptable(response: str) -> bool:
    """
    Phase 4 Validation Function:
    Checks for empty responses, whitespace-only content, or basic error strings.
    Returns True if acceptable, False otherwise.
    """
    if not response or not isinstance(response, str):
        return False

    cleaned = response.strip()
    if not cleaned:
        return False

    lower_resp = cleaned.lower()
    for err in BASIC_ERROR_STRINGS:
        if lower_resp.startswith(err):
            logger.warning(f"Response rejected by basic validator: matched error string '{err}'")
            return False

    return True


class Agent2Evaluator:
    """
    Agent 2: Response Evaluator and Validator using LLM-as-a-Judge (Gemini 2.5 Flash)
    along with heuristic and basic error checks.
    """

    def __init__(self, use_judge=True):
        self.validator_model = settings.VALIDATOR_MODEL  # gemini-2.5-flash
        self._validator_client = None
        if use_judge:
            self._init_validator_client()

    def _init_validator_client(self):
        gemini_key = settings.GEMINI_API_KEY or settings.GOOGLE_API_KEY
        if gemini_key:
            try:
                from langchain_google_genai import ChatGoogleGenerativeAI
                self._validator_client = ChatGoogleGenerativeAI(
                    model=self.validator_model,
                    google_api_key=gemini_key,
                    temperature=0.1,
                    max_output_tokens=512, timeout=settings.PROVIDER_TIMEOUT_SECONDS, max_retries=0
                )
                logger.info(f"Agent 2 initialized LLM validator with {self.validator_model}")
            except Exception:
                logger.warning("Could not initialize Gemini validator client")
                self._validator_client = None

    def validate_response(self, response_text: str, prompt: Optional[str] = None, selected_model: str = "llm") -> Tuple[bool, str]:
        """
        Validates response combining basic acceptance check and optional Gemini judge.
        """
        if not is_response_acceptable(response_text):
            return False, "Response is empty or contains error strings."

        lower_resp = response_text.lower()
        for trigger in REFUSAL_TRIGGERS:
            if trigger in lower_resp:
                return False, f"Model refused instruction: detected '{trigger}'."

        words = response_text.split()
        if len(words) > 30:
            unique_ratio = len(set(words)) / len(words)
            if unique_ratio < 0.20:
                return False, f"Degenerative repetition loop detected (unique ratio {unique_ratio:.2f})."

        # Optional LLM Judge if Gemini API key is configured and prompt is passed
        if self._validator_client is not None and prompt:
            try:
                from langchain_core.messages import HumanMessage, SystemMessage
                system_prompt = (
                    "You are an impartial AI judge. Evaluate whether the response answers the prompt. "
                    'Respond strictly in JSON: {"valid": true, "reason": "..."}'
                )
                user_msg = f"User Prompt:\n{prompt}\n\nCandidate Response ({selected_model}):\n{response_text[:1500]}"
                judge_response = self._validator_client.invoke([
                    SystemMessage(content=system_prompt),
                    HumanMessage(content=user_msg)
                ])
                raw = _answer_text(judge_response)
                data = json.loads(raw[raw.index("{"):raw.rindex("}") + 1])
                if isinstance(data.get("valid"), bool):
                    return data["valid"], f"{self.validator_model}: {data.get('reason', 'Reviewed')}"
            except Exception:
                logger.warning("Optional judge unavailable or returned invalid JSON")
            return True, "Local checks passed. Optional judge did not return a verdict."

        return True, "Local checks passed."
