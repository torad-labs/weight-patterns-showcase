import json
import re
import sys
import unittest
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
