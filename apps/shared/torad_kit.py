"""Serve the same local design kit used by the static workspaces."""
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().with_name("torad-kit")
TORAD_HEAD_INCLUDES = """<link rel="stylesheet" href="/torad-kit/tokens.css">
<link rel="stylesheet" href="/torad-kit/components/bundle.css">
<script src="/torad-kit/react-globals.js"></script>
<script src="/torad-kit/components/bundle.js"></script>
<script src="/torad-kit/workspaces.js"></script>"""
TYPES = {
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".woff2": "font/woff2",
    ".ttf": "font/ttf",
    ".webp": "image/webp",
    ".txt": "text/plain; charset=utf-8",
}


def resolve_torad_asset(request_path):
    """Return (status, type, bytes), or None for a non-kit route."""
    path = urlsplit(request_path).path
    prefix = "/torad-kit/"
    if not path.startswith(prefix):
        return None
    name = unquote(path[len(prefix):])
    if not name or "\0" in name or "\\" in name or ".." in Path(name).parts or Path(name).is_absolute():
        return 403, TYPES[".txt"], b"Forbidden"
    target = (ROOT / name).resolve()
    if ROOT not in target.parents:
        return 403, TYPES[".txt"], b"Forbidden"
    if target.suffix not in TYPES or not target.is_file():
        return 404, TYPES[".txt"], b"Not found"
    return 200, TYPES[target.suffix], target.read_bytes()


def try_serve_torad_asset(handler, request_path=None, head_only=False):
    result = resolve_torad_asset(request_path or handler.path)
    if result is None:
        return False
    status, mime, body = result
    handler.send_response(status)
    handler.send_header("Content-Type", mime)
    handler.send_header("Content-Length", str(len(body)))
    handler.send_header("Cache-Control", "no-cache")
    handler.send_header("X-Content-Type-Options", "nosniff")
    handler.end_headers()
    if not head_only:
        handler.wfile.write(body)
    return True
