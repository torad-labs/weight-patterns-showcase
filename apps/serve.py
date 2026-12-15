#!/usr/bin/env python3
"""Serve the public workspaces together on one read-only loopback origin."""
import argparse
import mimetypes
from functools import lru_cache
from pathlib import Path
import sys

APPS = Path(__file__).resolve().parent
for folder in ("run-monitor", "influence-observatory", "trace-path-card", "shared"):
    sys.path.insert(0, str(APPS / folder))

import influence_organization_observatory as influence
import live_monitor
import torad_kit
import trace_path_card as trace


@lru_cache(maxsize=1)
def archive():
    return influence.load_static_bundle()


def snapshot():
    ref = trace.build_compact_reference(trace.DEFAULT_COMPARISON)
    return trace.build_snapshot(trace.DEFAULT_RUN, compare_refs=[ref] if ref else [])


class WorkspaceHandler(live_monitor.Handler):
    def _api(self, path, query):
        if path == "/api/static":
            return self._json(archive())
        if path == "/api/live":
            return self._json(influence.load_live_track_snapshot(influence.DEFAULT_RUN_DIR))
        if path == "/api/snap":
            return self._json(snapshot())
        return super()._api(path, query)

    def _static(self, path):
        pages = {
            "/": "index.html",
            "/index.html": "index.html",
            "/faraday-observatory/": "faraday-observatory/index.html",
            "/decode-replay/": "decode-replay/index.html",
        }
        if path == "/run-monitor/":
            return super()._static("/index.html")
        if path == "/influence-observatory/":
            return self._send(200, influence.HTML_PAGE, live_monitor.STATIC_TYPES[".html"])
        if path == "/trace-path-card/":
            return self._send(200, trace.render_path_card_html(snapshot()), live_monitor.STATIC_TYPES[".html"])
        if path.startswith("/shared/torad-kit/"):
            return torad_kit.try_serve_torad_asset(self, self.path[len("/shared"):], self.command == "HEAD")
        if path.startswith("/decode-machine/") and not path.startswith("/decode-machine/public/"):
            root = APPS / "decode-machine" / "dist"
            name = path[len("/decode-machine/"):] or "index.html"
            if name in ("learning", "learning/"):
                name = "teaching.html"
            target = (root / name).resolve()
            if root not in target.parents or not target.is_file():
                if name == "index.html":
                    return self._send(200, (APPS / "decode-machine/setup.html").read_bytes(), live_monitor.STATIC_TYPES[".html"])
                raise live_monitor.NotFound(path)
            mime = mimetypes.guess_type(name)[0] or "application/octet-stream"
            return self._send(200, target.read_bytes(), mime)
        if path in pages:
            relative = pages[path]
        elif path in ("/decode-machine/public/replay/anatomy.json", "/decode-machine/public/replay/gemma4-e2b.json"):
            relative = path[1:]
        elif path.startswith("/decode-replay/") and len(path.split("/")) == 3 and path.endswith((".css", ".mjs")):
            relative = path[1:]
        else:
            return super()._static(path)
        target = (APPS / relative).resolve()
        if APPS not in target.parents or not target.is_file():
            raise live_monitor.NotFound(path)
        mime = live_monitor.STATIC_TYPES.get(target.suffix, live_monitor.STATIC_TYPES[".js"])
        self._send(200, target.read_bytes(), mime)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8090)
    args = parser.parse_args()
    server, _ = live_monitor.make_server(live_monitor.default_runs_dir(), port=args.port, handler_class=WorkspaceHandler)
    print(f"Research workspaces: http://127.0.0.1:{server.server_port}/", flush=True)
    with server:
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
