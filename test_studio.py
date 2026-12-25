"""Offline checks for Studio's HTTP handler and dataset partitions."""
import http.client
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch

import studio
import studio_data


class StudioAPI(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = studio.ThreadingHTTPServer(("127.0.0.1", 0), studio.Handler)
        cls.addClassCleanup(cls.server.server_close)
        thread = threading.Thread(target=cls.server.serve_forever, args=(0.02,), daemon=True)
        thread.start()
        cls.addClassCleanup(thread.join)
        cls.addClassCleanup(cls.server.shutdown)

    def request(self, path, expected, body=None, **headers):
        conn = http.client.HTTPConnection(*self.server.server_address, timeout=3)
        try:
            headers.setdefault("Content-Type", "application/json")
            conn.request("GET" if body is None else "POST", path, body, headers)
            response = conn.getresponse()
            result = json.loads(response.read())
            self.assertEqual(response.status, expected, result)
            if expected >= 400:
                self.assertTrue(result["error"])
            return result
        finally:
            conn.close()

    def test_status_and_origin(self):
        self.assertIn("state", self.request("/api/status", 200))
        self.request("/api/status", 403, Host="example.com")
        self.request("/api/stop", 403, "{}", Origin="http://example.com")
        self.request("/api/train", 403, "{}", **{"Content-Type":"text/plain"})

    def test_invalid_targets(self):
        with patch.object(studio, "run") as run:
            for n in [None, True, 0, -1, 100000.5, "abc"]:
                with self.subTest(params=n):
                    self.request("/api/train", 400, json.dumps({"params": n}))
            run.assert_not_called()
        self.request("/api/train", 400, "{")
        self.request("/api/train", 400, "[]")
        self.request("/api/chat", 400, '{"message":"  "}')

    def test_valid_target_dispatch(self):
        with patch.object(studio, "start") as start:
            self.request("/api/train", 200, '{"params":4000000}')
            start.assert_called_once_with(4000000)


class StudioData(unittest.TestCase):
    def test_split(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"datasets").mkdir()
            rows = [{"request":f"Question {i}", "answer":f"Answer {i//2}"} for i in range(100)]
            (root/"datasets"/"facts.json").write_text(json.dumps(rows))
            (root/"corrections.jsonl").write_text(json.dumps({
                "request":"Question 0?", "answer":"Better", "taught":True
            })+"\n")
            data = studio_data.prepare(root, 4000000, lambda _: None)
            self.assertEqual(data, studio_data.prepare(root, 4000000, lambda _: None))
            train, val, sources = data
            self.assertEqual(len(train)+len(val), 100)
            self.assertIn(("Question 0?", "Better"), train)
            self.assertTrue(val)
            self.assertFalse({a for q,a in train} & {a for q,a in val})
            self.assertEqual(set(sources), {"datasets/facts.json","corrections.jsonl"})


if __name__ == "__main__":
    unittest.main()
