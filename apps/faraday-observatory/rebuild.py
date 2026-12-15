#!/usr/bin/env python3
"""Freeze the public archive into the same Torad page served by server.py."""
import argparse
import json
from pathlib import Path

from server import HTML_PAGE, LEAN_SIM_PATH, load_real_archive_bundle


def render(sim_json: Path = LEAN_SIM_PATH) -> str:
    archive = load_real_archive_bundle(sim_json)
    data = json.dumps(archive, separators=(",", ":"), sort_keys=True, allow_nan=False)
    script = '<script type="application/json" id="archive">' + data.replace("<", "\\u003c") + '</script>'
    return HTML_PAGE.replace('/torad-kit/', '../shared/torad-kit/').replace('</head>', script + '\n</head>')


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim-json", type=Path, default=LEAN_SIM_PATH, help="Optional Lean simulation export")
    args = parser.parse_args()
    output = Path(__file__).with_name("index.html")
    output.write_bytes(render(args.sim_json).encode("utf-8"))
    print(f"Wrote {output.name}")
