"""Reconcile public implementation and source receipts without opening any declaration-supplied path."""
from collections import Counter
import json
from pathlib import Path

RUNS = "studies/04-round-2-overlap/runs"
ROOT = Path(__file__).resolve().parents[4]


def check_bindings(root, hashes, bindings, source_bindings):
    """Check the two multisets separately; repeated rows and their field of origin matter."""
    declarations = sorted((root/RUNS).glob("*/declaration.json"))
    expected = {"implementation": Counter(), "source_bindings": Counter()}
    for path in declarations:
        doc = json.loads(path.read_bytes())
        for field, rows in expected.items():
            for entry in doc.get(field, []):
                if not isinstance(entry, dict) or not entry.get("sha256"):
                    continue
                name = entry["record"]
                actual = hashes.get(name)
                status = ("unavailable" if actual is None else
                          "match" if actual == entry["sha256"] else "different bytes")
                rows[path.parent.name, name, entry["sha256"], status] += 1

    for field, entries in (("implementation", bindings), ("source_bindings", source_bindings)):
        observed = Counter((row["run"], row["record"], row["bound_sha256"], row["status"])
                           for row in entries)
        required = expected[field]
        if required != observed:
            raise ValueError(f"{field} multiset: {(required-observed).total()} missing, "
                             f"{(observed-required).total()} extra")

    python = sum(row["record"].endswith(".py") for row in bindings)
    tools = Counter(row["status"] for row in bindings if row["record"].startswith("tools/"))
    if (len(declarations), python, len(bindings)-python, len(source_bindings)) != (278, 15053, 1060, 26):
        raise ValueError("December release declaration coverage changed")
    if tools != {"match": 249, "different bytes": 12, "unavailable": 334}:
        raise ValueError("December release tools coverage changed")
    print(f"{len(bindings):,} implementation bindings ({python:,} Python, {len(bindings)-python:,} other); "
          f"{len(source_bindings)} source bindings; {tools.total()} tools: {dict(tools)}")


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
    check_bindings(ROOT, manifest, provenance["implementation_bindings"], provenance["source_bindings"])


if __name__ == "__main__":
    verify_release()
