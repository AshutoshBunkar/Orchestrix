"""Run python dashboard.py for the local Orchestrix UI."""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parent
FILES = {
    "/": ("web/index.html", "text/html"),
    "/answer.js": ("web/answer.js", "text/javascript"),
    "/app.js": ("web/app.js", "text/javascript"),
    "/style.css": ("web/style.css", "text/css"),
    "/results": ("benchmark_results.json", "application/json"),
}


class Dashboard(BaseHTTPRequestHandler):
    def do_GET(self):
        route = FILES.get(self.path.partition("?")[0])
        if not route:
            return self.send_error(404)
        path, mime = route
        try:
            data = (ROOT / path).read_bytes()
        except OSError:
            return self.send_error(404)
        self.send_response(200)
        self.send_header("Content-Type", mime + "; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-cache")
        self.end_headers()
        self.wfile.write(data)


def export():
    def read(name):
        return (ROOT / FILES[name][0]).read_text(encoding="utf-8-sig")

    data = read("/results").replace("<", r"\u003c")
    html = read("/").replace('<link rel="stylesheet" href="/style.css">',
                             f'<style>{read("/style.css")}</style>')
    html = html.replace('<script src="/answer.js"></script>',
                        f'<script>{read("/answer.js")}</script>')
    html = html.replace('<script src="/app.js"></script>',
                        f'<script type="application/json" id="snapshot">{data}</script>'
                        f'<script>{read("/app.js")}</script>')
    (ROOT / "Orchestrix.html").write_text(html, encoding="utf-8")


if __name__ == "__main__" and "--export" in sys.argv:
    export()
elif __name__ == "__main__":
    print("Orchestrix at http://127.0.0.1:8510", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8510), Dashboard).serve_forever()
