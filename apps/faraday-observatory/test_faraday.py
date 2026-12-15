import json
import re
import sys
import unittest
from unittest.mock import patch
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import rebuild


class ArchiveTest(unittest.TestCase):
    def test_archive_matches_offline_and_server(self):
        html = rebuild.render()
        self.assertEqual(html, Path(rebuild.__file__).with_name("index.html").read_text(encoding="utf-8"))
        self.assertNotIn('src="/torad-kit/', html)
        data = json.loads(re.search(r'id="archive">(.*?)</script>', html)[1])
        self.assertEqual(data, rebuild.load_real_archive_bundle())
        self.assertEqual([t["id"] for t in data["theorems"]],
                         ["k1", "k2", "k3", "k4a", "k4b", "k5", "k6", "k7", "k8"])
        for theorem in data["theorems"]:
            self.assertIn("theorem " + theorem["id"], theorem["lean_source"])
        self.assertEqual(len(data["real_layer_contrasts"]["same_desc"]), 35)
        self.assertEqual(data["real_transplants"]["n_events"], 73)
        self.assertEqual(sum("Phase IV" in c.get("note", "") for c in data["checkpoints"]), 2)

    def test_stale_card_stop_is_rejected(self):
        read = Path.read_text
        def stale(path, *args, **kwargs):
            raw = read(path,*args,**kwargs)
            if path.name == "solve_summary_erratum.json":
                doc = json.loads(raw)
                doc["corrections"]["B3"]["corrected"] = "converged"
                return json.dumps(doc)
            return raw
        with patch.object(Path,"read_text",stale), self.assertRaisesRegex(ValueError,"B3 stop"):
            rebuild.render()

    def test_december_tradeoffs(self):
        rows = rebuild.load_real_archive_bundle()["checkpoints"]
        harmony, s5, b3 = rows[-3:]
        self.assertIn("Selected P7: Clean 19/30, P2 6/16", harmony["detail"])
        self.assertIn("Terminal P9: Clean 16/30, P2 8/16", harmony["detail"])
        self.assertEqual(s5["method"], "3/538 tensors (0.56%)")
        self.assertIn("10,191,937 BF16 values changed (≈0.20% of 5.1B)", s5["note"])
        self.assertEqual(s5["detail"], "Clean 21/30 [5/16/2] · P2 12 raw → 13/16 [8/5/1] format-adjusted · "
                                      "Symbolic 5/24 [3/2/3]")
        self.assertEqual(b3["detail"], "Clean 11/30 [5/6/2] · P2 4/16 [4/0/5] · Symbolic 15/24 [6/9/0] · "
                                      "Both correct in 6/12 pairs")
        self.assertEqual(b3["stop"], "step_budget_exhausted")
        self.assertIn("2-step budget exhausted", b3["note"])
        self.assertEqual(s5["status"], "Exploratory")
        self.assertEqual(b3["status"], "Exploratory")
