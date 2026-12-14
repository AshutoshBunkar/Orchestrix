"""Share cooldowns across generation and judge calls in one API process."""
import time
from contextlib import contextmanager
from threading import Lock
from email.utils import parsedate_to_datetime
from math import isfinite


class CoolingDown(Exception):
    pass


def retry_after(exc):
    for _ in range(8):
        if exc is None:
            break
        response = getattr(exc, "response", None)
        headers = getattr(response, "headers", {}) or {}
        raw = headers.get("Retry-After") or headers.get("retry-after")
        if raw:
            try:
                delay = float(raw)
            except (ValueError, TypeError):
                try:
                    delay = parsedate_to_datetime(raw).timestamp() - time.time()
                except (ValueError, TypeError, OverflowError, AttributeError):
                    delay = 0
            if isfinite(delay) and delay > 0:
                return delay
        exc = exc.__cause__ or exc.__context__
    return 0


class ProviderGate:
    def __init__(self):
        self.lock = Lock()
        self.state = {}

    @contextmanager
    def permit(self, provider, classify):
        with self.lock:
            state = self.state.get(provider)
            if state:
                failures, until = state
                if time.monotonic() < until:
                    raise CoolingDown("provider_cooldown")
                # Allow exactly one recovery probe.
                self.state[provider] = (failures, float("inf"))
        try:
            yield
        except BaseException as exc:
            reason = classify(exc)
            limited = reason.endswith("_http_429")
            transient = reason.endswith(("_http_500", "_http_502", "_http_503", "_http_504"))
            with self.lock:
                if limited or transient:
                    count = self.state.get(provider, (0, 0))[0] + 1
                    delay = max(retry_after(exc), min(120, 5 * 2 ** min(5, count-1)))
                    self.state[provider] = (count, time.monotonic() + delay)
                elif state:
                    self.state.pop(provider, None)
            raise
        else:
            if state:
                with self.lock:
                    self.state.pop(provider, None)


gate = ProviderGate()
