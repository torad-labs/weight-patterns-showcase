import runpy
import unittest

from pipeline.research_guard import evidence_ledger as ledger


class Replay(unittest.TestCase):
    def test_duplicate_and_missing(self):
        for items in ([("x",1),("x",2)],):
            with self.assertRaises(ValueError):
                ledger.unique(items)
        with self.assertRaises(ValueError):
            ledger.paired({"x":True},{"y":True})
        with self.assertRaises(ValueError):
            ledger.pairs({str(i)+"n":True for i in range(24)})

    def test_missing_tools_binding_even_if_count_preserved(self):
        from pipeline.research_guard.release_bindings import check_bindings
        from tempfile import TemporaryDirectory
        import json
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"studies/04-round-2-overlap/runs/example/declaration.json"
            path.parent.mkdir(parents=True)
            names = ["tools/example.py","code/example.py"]
            path.write_text(json.dumps({"implementation":[dict(record=n,sha256="a"*64) for n in names]}))
            row = dict(run="example",record=names[1],bound_sha256="a"*64,status="match")
            with self.assertRaisesRegex(ValueError, "1 missing, 1 extra"):
                check_bindings(Path(tmp),dict.fromkeys(names,"a"*64),[row,row],[])

    def test_native_and_source_receipts_are_separate_multisets(self):
        from pipeline.research_guard.release_bindings import check_bindings
        from tempfile import TemporaryDirectory
        import json
        from pathlib import Path
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root/"studies/04-round-2-overlap/runs/example/declaration.json"
            path.parent.mkdir(parents=True)
            records = ["tools/check.ts", "dependencies/worker", "code/instrument.cpp"]
            entries = [dict(record=n, sha256="a"*64) for n in records]
            path.write_text(json.dumps({"implementation": entries + entries[:1],
                                        "source_bindings": entries[-1:]}))
            hashes = {records[0]: "b"*64, records[2]: "a"*64}
            rows = [dict(run="example", record=n, bound_sha256="a"*64, status=status)
                    for n, status in zip(records, ("different bytes", "unavailable", "match"))]
            implementation = rows + rows[:1]
            with self.assertRaisesRegex(ValueError, "implementation multiset: 1 missing, 1 extra"):
                check_bindings(root, hashes, rows + rows[1:2], rows[-1:])
            with self.assertRaisesRegex(ValueError, "source_bindings multiset: 1 missing, 1 extra"):
                check_bindings(root, hashes, implementation, [dict(rows[-1], status="unavailable")])
            with self.assertRaisesRegex(ValueError, "source_bindings multiset: 1 missing, 0 extra"):
                check_bindings(root, hashes, implementation, [])

    def test_packet_endpoints(self):
        data = ledger.build()
        self.assertEqual(len(data["arms"]), 49)
        runs = data["registry"]["runs"]
        self.assertEqual(len(runs),278)
        self.assertEqual(sum(r["result_sha256"] is not None for r in runs.values()),198)
        self.assertEqual(len(data["registry"]["packets"]),17)
        for row in data["arms"].values():
            for m in row["metrics"].values():
                k,g,l = m["kgl"]
                self.assertEqual((m["stock"], m["score"], m["net"]), (k+l,k+g,g-l))
        # Stock repeats across shards, but each (shard, arm) and non-stock tag must be unique.
        keyed = ledger.unique(((a["shard"],a["arm"]),a) for a in data["arms"].values())
        arms = ledger.unique((a["tag"],a) for a in keyed.values() if a["arm"] != "samecard_stock")
        overrides = ledger.read(ledger.INVENTORY)["overrides"]
        for tag,parent in (("samecard_armV2","V2"), ("samecard_armV1b","V1b")):
            row = arms[tag]
            self.assertEqual(row["parent_override"],parent)
            self.assertEqual(row["parent_sha256"],overrides[parent]["sha256"])
            self.assertEqual(row["override"],arms[parent]["override"])
            self.assertEqual(row["stop"],"comparator")
        aliases = data["registry"]["aliases"]
        self.assertEqual(len(aliases),2)
        for name,alias in aliases.items():
            target = alias["historical_alias_of"]
            self.assertNotEqual(name,target)
            self.assertEqual(ledger.digest((ledger.ROOT/name).read_bytes()),data["source_hashes"][target])
        self.assertEqual(data["harmony_v1"],dict(inside=66,total=66,stock=7,score=0,n=30))
        catalog = runpy.run_path(str(ledger.ROOT/"studies/04-round-2-overlap/make_catalog.py"))
        table = catalog["packet_table"]()
        for tag,role,closure,drift,clean,p2 in (
            ("P7","selected",36.62,.05796,[5,14,2],[3,3,6]),
            ("P9","terminal",37.819,.05777,[5,11,2],[4,4,5])):
            row = data["arms"]["v6/"+tag]
            self.assertEqual((row["role"],row["closure_pct"],row["right_drift"]),(role,closure,drift))
            self.assertEqual(row["metrics"]["clean"]["kgl"],clean)
            self.assertEqual(row["metrics"]["p2"]["kgl"],p2)
            self.assertIn(f"{tag} ({role}): {closure:.2f}% closure, {drift:.4f} drift, "
                          f"{sum(clean[:2])}/30 Clean, {sum(p2[:2])}/16 P2.", "\n".join(table))
        self.assertEqual(ledger.read(ledger.OUT.with_suffix(".json")), data)
        for tag, kgl, raw, adjusted, symbolic, pairs in (
            ("S4",[6,15,1],12,[8,5,1],[3,4,3],1),
            ("S5",[5,16,2],12,[8,5,1],[3,2,3],1),
            ("C2",[7,14,0],6,[6,0,3],[5,3,1],1),
            ("B3",[5,6,2],4,[4,0,5],[6,9,0],6),
            ("B4",[5,13,2],12,[8,4,1],[5,6,1],3)):
            m = arms[tag]["metrics"]
            self.assertEqual((m["clean"]["kgl"],m["p2_raw"]["score"],m["p2"]["kgl"],
                              m["symbolic"]["kgl"],m["both_correct"]["score"]),
                             (kgl,raw,adjusted,symbolic,pairs))
        self.assertEqual(arms["S5"]["override"]["changed"],10191937)
        self.assertEqual(arms["S5"]["original_right"],11)
        self.assertEqual(arms["S5"]["rescued_ids"],["p2a-02-m2-v9-d3-q22-h4"])
        for tag,n in (("C1b",9),("C2",13),("C3",6),("S5",3)):
            self.assertEqual(arms[tag]["override"]["tensors"],n)
        for tag in ("B3","B4"):
            self.assertEqual(arms[tag]["stop"],"step_budget_exhausted")
