import json
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from torad_kit import resolve_torad_asset


class KitTest(unittest.TestCase):
    def test_resources(self):
        tokens = json.loads(resolve_torad_asset("/torad-kit/tokens.json")[2])
        files = [font["file"] for font in tokens["type"]["fonts"]]
        for name in files + ["tokens.css", "react-globals.js", "components/bundle.css",
                             "components/bundle.js", "assets/Fold/Verdigris.webp"]:
            status, _, data = resolve_torad_asset("/torad-kit/" + name + "?v=1")
            self.assertEqual(status, 200, name)
            self.assertTrue(data)

    def test_other_routes_and_escapes(self):
        self.assertIsNone(resolve_torad_asset("/api/data"))
        for name in ("../index.html", "%2e%2e%2Foutside.js", "%00", "/absolute"):
            self.assertEqual(resolve_torad_asset("/torad-kit/" + name)[0], 403)
        self.assertEqual(resolve_torad_asset("/torad-kit/missing.css")[0], 404)
