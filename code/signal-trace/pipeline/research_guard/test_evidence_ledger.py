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

    def test_packet_endpoints(self):
        data = ledger.build()
        self.assertEqual(len(data["arms"]), 47)
        runs = data["registry"]["runs"]
        self.assertEqual(len(runs),274)
        self.assertEqual(sum(r["result_sha256"] is not None for r in runs.values()),194)
        self.assertEqual(len(data["registry"]["packets"]),17)
        for row in data["arms"].values():
            for m in row["metrics"].values():
                k,g,l = m["kgl"]
                self.assertEqual((m["stock"], m["score"], m["net"]), (k+l,k+g,g-l))
        arms = {a["tag"]:a for a in data["arms"].values()}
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
