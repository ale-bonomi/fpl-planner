"""Local page for this week's team sheet.

    fpldevil ui
    fpldevil --offline snapshots/gw14 ui --team 1234567
    fpldevil ui --build builds/latest      # reuse a gameweek build (fpldevil build)
"""
from __future__ import annotations

import json
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .analytics import build_analytics
from .api import FPLClient
from .context import GameContext, TeamClient, load_context
from .leagues import build_leagues, entry_leagues
from .week import build_week

PAGE = Path(__file__).with_name("static") / "index.html"
ROUTES = ("/api/week", "/api/leagues/list", "/api/leagues", "/api/analytics")


def make_handler(offline_dir: str | None, history_top: int, mode: str, time_limit: float,
                 build_dir: str | None = None, ctx: GameContext | None = None):
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, fmt, *args):
            print(f"[ui] {self.address_string()} {fmt % args}")

        def _send(self, code: int, body: bytes, content_type: str):
            self.send_response(code)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            if self.path.split("?", 1)[0] not in ("/", "/index.html"):
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            self._send(200, PAGE.read_text(encoding="utf-8").encode("utf-8"), "text/html; charset=utf-8")

        def do_POST(self):
            route = self.path.split("?", 1)[0]
            if route not in ROUTES:
                self._send(404, b"Not found", "text/plain; charset=utf-8")
                return
            length = int(self.headers.get("Content-Length") or 0)
            try:
                raw = json.loads(self.rfile.read(length) or b"{}")
                team_id = int(raw["team_id"])
            except (ValueError, KeyError, TypeError, json.JSONDecodeError):
                self._send(400, json.dumps({"error": "Enter a team ID, the number from your Points page."}).encode(),
                           "application/json")
                return
            try:
                if ctx is not None and build_dir:
                    client = TeamClient(Path(build_dir) / "snapshot", offline_dir=offline_dir)
                else:
                    client = FPLClient(offline_dir=offline_dir) if offline_dir else FPLClient()
                if route == "/api/week":
                    payload = build_week(client, team_id, history_top=history_top, mode=mode,
                                         time_limit=time_limit, ctx=ctx)
                elif route == "/api/leagues/list":
                    payload = {"leagues": entry_leagues(client, team_id)}
                elif route == "/api/leagues":
                    ids = [int(x) for x in (raw.get("league_ids") or [])]
                    nemesis = raw.get("nemesis")
                    payload = build_leagues(client, team_id, ids, strategy=str(raw.get("strategy") or "medium"),
                                            horizon=int(raw.get("horizon") or 3), history_top=history_top,
                                            nemesis=int(nemesis) if nemesis else None, ctx=ctx)
                else:
                    payload = build_analytics(client, team_id, ctx=ctx)
            except Exception as exc:  # noqa: BLE001
                self._send(400, json.dumps({"error": str(exc)}).encode(), "application/json")
                return
            self._send(200, json.dumps(payload).encode(), "application/json")

    return Handler


def serve(port: int = 8765, offline_dir: str | None = None, *, history_top: int = 150,
          mode: str = "short", time_limit: float = 45.0, open_browser: bool = True,
          team_id: int | None = None, build_dir: str | None = None) -> None:
    if not PAGE.exists():
        raise SystemExit(f"Missing {PAGE}")
    ctx = None
    if build_dir:
        ctx = load_context(build_dir)
        print(f"Loaded the GW{ctx.gw} build from {build_dir} ({len(ctx.histories)} player histories)")
    server = ThreadingHTTPServer(("127.0.0.1", port),
                                 make_handler(offline_dir, history_top, mode, time_limit, build_dir, ctx))
    url = f"http://127.0.0.1:{port}/"
    if team_id:
        url += f"?team={int(team_id)}"
    print(f"This week: {url}")
    print("Ctrl-C to stop. Concession logs, roles and snapshots stay on the command line.")
    if open_browser:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()
