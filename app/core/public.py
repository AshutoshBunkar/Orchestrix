"""Single-worker portfolio deployment. Counters reset on restart."""
import asyncio
import ipaddress
import os
import secrets
import time
from collections import deque
from contextvars import ContextVar
from urllib.parse import urlparse

from fastapi.responses import FileResponse, JSONResponse
from core.config import BASE_DIR, settings

visitor = ContextVar("visitor", default=None)


class Limits:
    def __init__(self):
        self.day = -1
        self.recent = deque()

    def allow(self, ip, generation):
        now = time.time()
        if self.day != int(now // 86400):
            self.day = int(now // 86400)
            self.total = 0
            self.daily = {}
        while self.recent and self.recent[0][0] < now - 60:
            self.recent.popleft()
        if len(self.recent) >= 120 or sum(k == ip and g == generation for _,k,g in self.recent) >= (5 if generation else 20):
            return False
        if generation:
            if self.total >= settings.DAILY_LIMIT or self.daily.get(ip, 0) >= 20:
                return False
            self.total += 1
            self.daily[ip] = self.daily.get(ip, 0) + 1
        self.recent.append((now, ip, generation))
        return True


def configure(app):
    from dashboard import FILES
    limits = Limits()
    slots = asyncio.Semaphore(2)

    def serve(name, mime):
        def endpoint():
            return FileResponse(BASE_DIR / name, media_type=mime)
        return endpoint

    for path, (name, mime) in FILES.items():
        app.add_api_route(path, serve(name, mime), methods=["GET"], include_in_schema=False)

    @app.middleware("http")
    async def protect(request, call_next):
        path = request.url.path.rstrip("/")
        session = request.cookies.get("orch_session")
        if not session or len(session) != 32:
            session = secrets.token_hex(16)
        if request.method == "POST":
            if path not in ("/api/v1/ask", "/api/v1/route", "/api/v1/predict-scores"):
                return JSONResponse({"detail":"Operation disabled."}, 403)
            origin = request.headers.get("origin")
            if origin and urlparse(origin).netloc != request.headers.get("host"):
                return JSONResponse({"detail":"Origin denied."}, 403)
            if request.headers.get("content-type","").split(";")[0] != "application/json":
                return JSONResponse({"detail":"JSON required."}, 415)
            length = request.headers.get("content-length","")
            if not length.isdigit() or len(length)>5 or int(length)>16384:
                return JSONResponse({"detail":"Request too large."}, 413)
            ip = request.client.host
            if os.getenv("RENDER") == "true":
                forwarded = request.headers.get("x-forwarded-for","").split(",")[-1].strip()
                try:
                    ip = str(ipaddress.ip_address(forwarded))
                except ValueError:
                    pass
            if slots.locked():
                return JSONResponse({"detail":"Server busy. Try again shortly."},503)
            if not limits.allow(ip, path != "/api/v1/predict-scores"):
                return JSONResponse({"detail":"Demo limit reached. Try again later."},429)
            token = visitor.set(session)
            try:
                async with slots:
                    response = await call_next(request)
            finally:
                visitor.reset(token)
        else:
            response = await call_next(request)
        if session != request.cookies.get("orch_session"):
            response.set_cookie("orch_session",session,httponly=True,secure=True,samesite="strict")
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Content-Security-Policy"] = "default-src 'self'; style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; font-src https://fonts.gstatic.com; img-src 'self' data:; frame-ancestors 'none'; base-uri 'none'"
        response.headers["Cache-Control"] = "no-store"
        return response
