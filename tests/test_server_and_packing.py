import json
import py_compile
import threading
import unittest
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from holokv.server import MockHoloKVEngine, _make_handler

ROOT = Path(__file__).resolve().parents[1]


class HoloKVServerAndPluginTests(unittest.TestCase):
    def test_packed_cache_and_server_compile(self):
        for rel in ("holokv/packed_kv_cache.py", "holokv/server.py"):
            py_compile.compile(str(ROOT / rel), doraise=True)

    def test_lmstudio_plugin_manifest_valid(self):
        manifest_path = ROOT / "plugins" / "lmstudio-holokv" / "manifest.json"
        self.assertTrue(manifest_path.exists())
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        self.assertEqual(manifest["type"], "plugin")
        self.assertEqual(manifest["runner"], "node")
        self.assertEqual(manifest["name"], "holokv-local-engine")

    def test_mock_server_health_and_sse_streaming(self):
        engine = MockHoloKVEngine(model_id="test-9b", mode="holokv_adaptive")
        httpd = ThreadingHTTPServer(("127.0.0.1", 0), _make_handler(engine))
        port = httpd.server_address[1]
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            # 1) Health endpoint
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=5) as resp:
                health = json.loads(resp.read().decode("utf-8"))
                self.assertEqual(health["status"], "ok")
                self.assertEqual(health["model"], "test-9b")

            # 2) Streaming SSE chat completion (same payload LM Studio Generator sends)
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/chat/completions",
                data=json.dumps(
                    {
                        "messages": [{"role": "user", "content": "Verify HoloKV 9B bridge"}],
                        "stream": True,
                        "holokv_mode": "holokv_adaptive",
                    }
                ).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            deltas = []
            stats = None
            saw_done = False
            with opener.open(req, timeout=5) as resp:
                for raw_line in resp:
                    line = raw_line.decode("utf-8").strip()
                    if not line.startswith("data:"):
                        continue
                    payload = line[5:].strip()
                    if payload == "[DONE]":
                        saw_done = True
                        continue
                    chunk = json.loads(payload)
                    delta = chunk["choices"][0]["delta"].get("content")
                    if delta:
                        deltas.append(delta)
                    if "holokv_stats" in chunk:
                        stats = chunk["holokv_stats"]

            joined = "".join(deltas)
            self.assertIn("<think>", joined)
            self.assertIn("</think>", joined)
            self.assertIn("HoloKV local bridge is connected", joined)
            self.assertTrue(saw_done)
            self.assertIsNotNone(stats)
            self.assertGreater(stats["vram_reduction_pct"], 50.0)
        finally:
            httpd.shutdown()
            httpd.server_close()


if __name__ == "__main__":
    unittest.main()
