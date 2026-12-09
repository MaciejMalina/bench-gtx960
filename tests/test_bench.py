import csv
import io
import json
import pathlib
import sys
import tempfile
import unittest
import urllib.error
import urllib.parse
from contextlib import redirect_stderr, redirect_stdout
from unittest import mock

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import bench  # noqa: E402


class TestParsingAndPrompts(unittest.TestCase):
    def test_prompt_word_counts(self) -> None:
        bench_words = len(bench.BENCH_PROMPT.split())
        self.assertGreaterEqual(bench_words, 260)
        self.assertLessEqual(bench_words, 340)

        summary_words = len(bench.SUMMARY_EN_PARAGRAPH.split())
        self.assertGreaterEqual(summary_words, 100)
        self.assertLessEqual(summary_words, 145)

    def test_parse_nvidia_smi(self) -> None:
        self.assertEqual(bench.parse_nvidia_smi_output("2048\n"), 2048.0)
        self.assertEqual(bench.parse_nvidia_smi_output("1024\n512\n"), 1536.0)
        self.assertIsNone(bench.parse_nvidia_smi_output("[N/A]\n"))
        self.assertIsNone(bench.parse_nvidia_smi_output(""))

    def test_parse_free_m(self) -> None:
        sample = (
            "               total        used        free      shared  buff/cache   available\n"
            "Mem:           15872        3210        9812         120        2849       12231\n"
            "Swap:           2048           0        2048\n"
        )
        used, avail = bench.parse_free_m_output(sample)
        self.assertEqual(used, 3210.0)
        self.assertEqual(avail, 12231.0)
        self.assertEqual(bench.parse_free_m_output(""), (None, None))

    def test_parse_docker_mem_usage(self) -> None:
        self.assertAlmostEqual(bench.parse_docker_mem_usage("512.5MiB / 15.5GiB"), 512.5, places=3)
        self.assertAlmostEqual(bench.parse_docker_mem_usage("2GiB / 16GiB"), 2048.0, places=3)
        self.assertAlmostEqual(bench.parse_docker_mem_usage("1024KiB / 16GiB"), 1.0, places=3)
        self.assertAlmostEqual(
            bench.parse_docker_mem_usage("100MB / 16GB"),
            100_000_000 / (1024 * 1024),
            places=3,
        )
        self.assertIsNone(bench.parse_docker_mem_usage("-- / --"))

    def test_sanitize_model_name(self) -> None:
        self.assertEqual(bench.sanitize_model_name("qwen2.5:7b-instruct"), "qwen2.5_7b-instruct")
        self.assertEqual(bench.sanitize_model_name("hf.co/org/model:q4"), "hf.co_org_model_q4")

    def test_compute_metrics(self) -> None:
        resp = {
            "load_duration": 2_500_000_000,
            "prompt_eval_count": 300,
            "prompt_eval_duration": 1_500_000_000,
            "eval_count": 256,
            "eval_duration": 8_000_000_000,
        }
        m = bench.compute_metrics(resp)
        self.assertEqual(m["load_s"], "2.5000")
        self.assertEqual(m["prompt_tok_s"], "200.00")
        self.assertEqual(m["gen_tok_s"], "32.00")
        self.assertEqual(m["eval_count"], 256)
        self.assertEqual(m["prompt_eval_count"], 300)

        zero_m = bench.compute_metrics({"eval_count": 10, "eval_duration": 0})
        self.assertEqual(zero_m["gen_tok_s"], "")


class TestQualityEvaluators(unittest.TestCase):
    def test_invoice_json_eval(self) -> None:
        valid, _ = bench.evaluate_invoice_json('{"number": "INV-1", "total": 100}')
        self.assertEqual(valid, "tak")
        valid_bad, _ = bench.evaluate_invoice_json("not json")
        self.assertEqual(valid_bad, "nie")

    def test_tool_call_eval(self) -> None:
        ok, _ = bench.evaluate_tool_call(
            '{"name": "get_weather", "arguments": {"city": "Gdańsk", "unit": "C"}}'
        )
        self.assertEqual(ok, "pass")

        ok_fenced, note = bench.evaluate_tool_call(
            '```json\n{"name": "get_weather", "arguments": {"city": "Gdansk", "unit": "C"}}\n```'
        )
        self.assertEqual(ok_fenced, "pass")
        self.assertIn("markdown_fenced", note)

        bad_city, _ = bench.evaluate_tool_call(
            '{"name": "get_weather", "arguments": {"city": "Warsaw", "unit": "C"}}'
        )
        self.assertEqual(bad_city, "fail")

        bad_name, _ = bench.evaluate_tool_call(
            '{"name": "weather", "arguments": {"city": "Gdańsk", "unit": "C"}}'
        )
        self.assertEqual(bad_name, "fail")

    def test_python_fn_eval(self) -> None:
        good_resp = (
            "Here is the solution:\n"
            "```python\n"
            "def is_palindrome(s: str) -> bool:\n"
            "    cleaned = ''.join(ch.lower() for ch in s if ch.isalnum())\n"
            "    return cleaned == cleaned[::-1]\n"
            "```\n"
        )
        valid, note = bench.evaluate_python_fn(good_resp)
        self.assertEqual(valid, "pass", msg=note)

        bad_resp = "```python\ndef is_palindrome(s: str) -> bool:\n    return False\n```"
        valid_bad, _ = bench.evaluate_python_fn(bad_resp)
        self.assertEqual(valid_bad, "fail")

        slow_resp = (
            "```python\nimport time\ndef is_palindrome(s: str) -> bool:\n"
            "    time.sleep(5)\n    return True\n```"
        )
        valid_slow, note_slow = bench.evaluate_python_fn(slow_resp, timeout=1)
        self.assertEqual(valid_slow, "fail")
        self.assertIn("timeout", note_slow)


class TestDryRunCLI(unittest.TestCase):
    def test_dry_run_12_trials_and_no_external_calls(self) -> None:
        stdout_buf = io.StringIO()
        with mock.patch.object(bench, "_run_cmd", side_effect=AssertionError("should not run cmd")):
            with redirect_stdout(stdout_buf):
                rc = bench.main(
                    [
                        "--dry-run",
                        "--models",
                        "a,b",
                        "--ctx",
                        "4096,8192",
                        "--max-gpu-layers",
                        '{"a":20,"b":15}',
                    ]
                )
        self.assertEqual(rc, 0)
        output = stdout_buf.getvalue()
        self.assertIn("Planned benchmark trials (12):", output)
        self.assertIn("model=a | num_ctx=4096 | num_gpu=20", output)
        self.assertIn("model=b | num_ctx=8192 | num_gpu=15", output)
        self.assertIn("model=b | num_ctx=8192 | num_gpu=auto", output)
        self.assertIn("results.csv", output)

    def test_dry_run_without_max_gpu_layers_exits_2(self) -> None:
        stderr_buf = io.StringIO()
        with redirect_stderr(stderr_buf):
            with self.assertRaises(SystemExit) as ctx:
                bench.main(["--dry-run", "--models", "a,b", "--ctx", "4096,8192"])
        self.assertEqual(ctx.exception.code, 2)
        self.assertIn("--max-gpu-layers", stderr_buf.getvalue())

    def test_dry_run_explicit_gpu_layers_without_max(self) -> None:
        stdout_buf = io.StringIO()
        with redirect_stdout(stdout_buf):
            rc = bench.main(
                [
                    "--dry-run",
                    "--models",
                    "a,b",
                    "--ctx",
                    "4096",
                    "--gpu-layers",
                    "0,10,auto",
                    "--skip-quality",
                ]
            )
        self.assertEqual(rc, 0)
        self.assertIn("Planned benchmark trials (6):", stdout_buf.getvalue())


class _FakeHTTPResponse:
    def __init__(self, payload_bytes: bytes) -> None:
        self._buf = io.BytesIO(payload_bytes)

    def read(self) -> bytes:
        return self._buf.read()

    def readline(self) -> bytes:
        return self._buf.readline()

    def __enter__(self) -> "_FakeHTTPResponse":
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        self._buf.close()
        return False


class _MockOllamaTransport:
    def __init__(self) -> None:
        self.requests = []
        self.loaded_models = set()
        self.fail_models = set()

    def urlopen(self, req, timeout=None):
        path = urllib.parse.urlparse(req.full_url).path
        method = req.get_method()

        if method == "GET" and path == "/api/ps":
            body = json.dumps(
                {"models": [{"name": m, "model": m} for m in sorted(self.loaded_models)]}
            ).encode("utf-8")
            return _FakeHTTPResponse(body)

        if method == "POST" and path == "/api/generate":
            payload = json.loads(req.data.decode("utf-8"))
            self.requests.append((path, payload))
            model = payload.get("model", "")

            if model in self.fail_models and payload.get("keep_alive") != 0:
                raise urllib.error.HTTPError(
                    req.full_url,
                    500,
                    "Internal Server Error",
                    hdrs=None,
                    fp=io.BytesIO(b'{"error":"simulated server error"}'),
                )

            if payload.get("keep_alive") == 0 and "prompt" not in payload:
                self.loaded_models.discard(bench.normalize_model_name(model))
                return _FakeHTTPResponse(b'{"done":true}')

            self.loaded_models.add(bench.normalize_model_name(model))

            if payload.get("stream") is True:
                return _FakeHTTPResponse(
                    b'{"response":"Hi","done":false}\n{"response":"","done":true}\n'
                )

            prompt = payload.get("prompt", "")
            if payload.get("format") == "json":
                text = json.dumps(
                    {
                        "number": "INV-2026-0412",
                        "date": "2026-03-15",
                        "seller": "NorthSea Hardware Sp. z o.o.",
                        "items": [],
                        "total": "1485.00 PLN",
                    }
                )
            elif "get_weather" in prompt:
                text = json.dumps(
                    {"name": "get_weather", "arguments": {"city": "Gdańsk", "unit": "C"}}
                )
            elif "is_palindrome" in prompt:
                text = (
                    "```python\n"
                    "def is_palindrome(s: str) -> bool:\n"
                    "    t = ''.join(c.lower() for c in s if c.isalnum())\n"
                    "    return t == t[::-1]\n"
                    "```"
                )
            else:
                text = "Sentence one. Sentence two."

            resp_obj = {
                "model": model,
                "response": text,
                "done": True,
                "load_duration": 1_200_000_000,
                "prompt_eval_count": 320,
                "prompt_eval_duration": 1_600_000_000,
                "eval_count": 256,
                "eval_duration": 4_000_000_000,
            }
            return _FakeHTTPResponse(json.dumps(resp_obj).encode("utf-8"))

        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", hdrs=None, fp=None)


class TestEndToEndWithMockOllama(unittest.TestCase):
    def setUp(self) -> None:
        self.transport = _MockOllamaTransport()
        self.host = "http://127.0.0.1:11434"

    def test_full_run_benchmark_and_quality(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.object(bench.urllib.request, "urlopen", side_effect=self.transport.urlopen),
                mock.patch.object(bench, "sample_vram_mib", return_value=2450.0),
                mock.patch.object(bench, "sample_ram_mib", return_value=(4100.0, 8000.0)),
                mock.patch.object(bench, "sample_container_rss_mib", return_value=1500.5),
                redirect_stdout(io.StringIO()),
            ):
                rc = bench.main(
                    [
                        "--host",
                        self.host,
                        "--models",
                        "demo:7b",
                        "--ctx",
                        "4096",
                        "--max-gpu-layers",
                        '{"demo:7b":18}',
                        "--out",
                        tmpdir,
                    ]
                )
            self.assertEqual(rc, 0)

            results_csv = pathlib.Path(tmpdir) / "results.csv"
            self.assertTrue(results_csv.exists())
            with results_csv.open("r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 3)
            self.assertEqual(list(rows[0].keys()), bench.RESULTS_COLUMNS)
            self.assertEqual([r["num_gpu"] for r in rows], ["0", "18", "auto"])
            for r in rows:
                self.assertEqual(r["error"], "")
                self.assertEqual(r["load_s"], "1.2000")
                self.assertEqual(r["prompt_tok_s"], "200.00")
                self.assertEqual(r["gen_tok_s"], "64.00")
                self.assertTrue(float(r["ttft_s"]) >= 0.0)
                self.assertEqual(r["vram_mib_peak"], "2450.0")
                self.assertEqual(r["ram_used_mib_peak"], "4100.0")
                self.assertEqual(r["container_rss_mib_peak"], "1500.5")

            # Verify 'auto' trial omitted num_gpu from options.
            main_reqs = [
                p
                for path, p in self.transport.requests
                if path == "/api/generate" and p.get("stream") is False and p.get("prompt") == bench.BENCH_PROMPT
            ]
            self.assertEqual(len(main_reqs), 3)
            self.assertEqual(main_reqs[0]["options"]["num_gpu"], 0)
            self.assertEqual(main_reqs[1]["options"]["num_gpu"], 18)
            self.assertNotIn("num_gpu", main_reqs[2]["options"])

            # Verify model was unloaded at end.
            self.assertEqual(self.transport.loaded_models, set())

            # Verify quality outputs.
            ans_dir = pathlib.Path(tmpdir) / "answers" / "demo_7b"
            for idx, name in [
                (1, "summary_en"),
                (2, "invoice_json"),
                (3, "tool_call"),
                (4, "python_fn"),
                (5, "pl_question"),
            ]:
                self.assertTrue((ans_dir / f"{idx}_{name}.txt").exists())

            with (ans_dir / "quality.csv").open("r", encoding="utf-8", newline="") as fh:
                q_rows = list(csv.DictReader(fh))
            self.assertEqual(len(q_rows), 5)
            q_map = {r["task"]: r["valid"] for r in q_rows}
            self.assertEqual(q_map["summary_en"], "manual")
            self.assertEqual(q_map["invoice_json"], "tak")
            self.assertEqual(q_map["tool_call"], "pass")
            self.assertEqual(q_map["python_fn"], "pass")
            self.assertEqual(q_map["pl_question"], "manual")

    def test_low_ram_skips_trial(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.object(bench.urllib.request, "urlopen", side_effect=self.transport.urlopen),
                mock.patch.object(bench, "sample_ram_mib", return_value=(14500.0, 900.0)),
                redirect_stdout(io.StringIO()),
            ):
                rc = bench.main(
                    [
                        "--host",
                        self.host,
                        "--models",
                        "demo:7b",
                        "--ctx",
                        "4096",
                        "--gpu-layers",
                        "auto",
                        "--skip-quality",
                        "--out",
                        tmpdir,
                    ]
                )
            self.assertEqual(rc, 0)
            self.assertEqual(len(self.transport.requests), 0)
            with (pathlib.Path(tmpdir) / "results.csv").open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["error"], "low_ram")

    def test_http_error_records_row_and_continues(self) -> None:
        self.transport.fail_models.add("bad:1b")
        with tempfile.TemporaryDirectory() as tmpdir:
            with (
                mock.patch.object(bench.urllib.request, "urlopen", side_effect=self.transport.urlopen),
                mock.patch.object(bench, "sample_vram_mib", return_value=None),
                mock.patch.object(bench, "sample_ram_mib", return_value=(None, None)),
                mock.patch.object(bench, "sample_container_rss_mib", return_value=None),
                redirect_stdout(io.StringIO()),
            ):
                rc = bench.main(
                    [
                        "--host",
                        self.host,
                        "--models",
                        "bad:1b,good:1b",
                        "--ctx",
                        "4096",
                        "--gpu-layers",
                        "auto",
                        "--skip-quality",
                        "--out",
                        tmpdir,
                    ]
                )
            self.assertEqual(rc, 0)
            with (pathlib.Path(tmpdir) / "results.csv").open("r", encoding="utf-8") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 2)
            self.assertNotEqual(rows[0]["error"], "")
            self.assertEqual(rows[1]["error"], "")
            self.assertEqual(rows[1]["vram_mib_peak"], "")
            self.assertEqual(rows[1]["ram_used_mib_peak"], "")
            self.assertEqual(rows[1]["container_rss_mib_peak"], "")


if __name__ == "__main__":
    unittest.main()
