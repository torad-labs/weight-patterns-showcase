import json
import sys
import threading
import unittest
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import urlopen

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import serve


class WorkspaceTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        monitor = serve.live_monitor
        cls.server, _ = monitor.make_server(monitor.default_runs_dir(), port=0,
                                            handler_class=serve.WorkspaceHandler)
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def get(self, path):
        with urlopen(f"http://127.0.0.1:{self.server.server_port}/{path}") as response:
            self.assertEqual(response.status, 200)
            return response.read()

    def test_launcher_and_viewers(self):
        for path in ("", "run-monitor/", "trace-path-card/", "influence-observatory/",
                     "faraday-observatory/", "decode-replay/", "decode-machine/"):
            self.assertIn(b"<html", self.get(path), path)
        self.assertEqual(self.get("torad-kit/tokens.css"), self.get("shared/torad-kit/tokens.css"))
        self.assertIn(b"mountInternal", self.get("decode-replay/internal-app.mjs"))
        self.assertEqual(json.loads(self.get("api/snap"))["path"]["n_done"], 70)
        self.assertTrue(json.loads(self.get("api/live"))["archived"])
        self.assertTrue(json.loads(self.get("api/archive"))["records"])

    def test_no_project_tree_or_source_listing(self):
        for path in ("serve.py", "run-monitor/live_monitor.py", "shared/torad_kit.py",
                     "decode-machine/../package.json", "decode-replay/../main.mjs"):
            with self.assertRaises(HTTPError) as exc:
                self.get(path)
            self.assertIn(exc.exception.code, (403, 404))
