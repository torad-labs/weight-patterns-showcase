"""Reconcile public Python receipts without opening any declaration-supplied path."""
from collections import Counter
import json
from pathlib import Path

RUNS = "studies/04-round-2-overlap/runs"
ROOT = Path(__file__).resolve().parents[4]


def check_bindings(root, hashes, bindings):
    expected = Counter()
    declarations = sorted((root/RUNS).glob("*/declaration.json"))
    for path in declarations:
        for entry in json.loads(path.read_bytes()).get("implementation", []):
            if not isinstance(entry, dict) or not entry.get("sha256"):
                continue
            name = entry.get("record", "")
            if not name.endswith(".py"):
                continue
            actual = hashes.get(name)
            status = ("unavailable" if actual is None else
                      "match" if actual == entry["sha256"] else "different bytes")
            expected[path.parent.name, name, entry["sha256"], status] += 1
    observed = Counter((row["run"], row["record"], row["bound_sha256"], row["status"])
                       for row in bindings)
    if expected != observed:
        raise ValueError(f"implementation multiset: {(expected-observed).total()} missing, "
                         f"{(observed-expected).total()} extra")
    tools = Counter(row["status"] for row in bindings if row["record"].startswith("tools/"))
    if len(declarations) != 274 or expected.total() != 14836 or tools != {
            "match":249, "different bytes":8, "unavailable":2}:
        raise ValueError("December release declaration coverage changed")
    return expected.total(), tools


def verify_release():
    provenance = json.loads((ROOT/"EXPORT-PROVENANCE.json").read_bytes())
    if provenance["blocking_findings"]:
        raise ValueError("unresolved export findings")
    manifest = {}
    for line in (ROOT/"MANIFEST.sha256").read_text().splitlines():
        sha, name = line.split("  ",1)
        if name != "EXPORT-PROVENANCE.json":
            manifest[name] = sha
    if manifest != {k:v["public_sha256"] for k,v in provenance["files"].items()}:
        raise ValueError("public provenance does not cover manifest payload")
    count, tools = check_bindings(ROOT, manifest, provenance["implementation_bindings"])
    print(f"{count:,}/{count:,} implementation bindings; {tools.total()} tools: {dict(tools)}")


if __name__ == "__main__":
    verify_release()
