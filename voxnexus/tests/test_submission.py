import copy
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

HERE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(HERE))
import submit_hf
import job_status
import check_environment


class ProtocolTests(unittest.TestCase):
    def setUp(self):
        self.protocol = json.loads((HERE / "protocol.json").read_text())

    def test_complete_payload_and_source_pins(self):
        protocol, command = submit_hf.make_command()
        self.assertLess(len(command.encode()), 120000)
        self.assertEqual(protocol["batch_size"], 256)
        for group in protocol["groups"]:
            runner = HERE / "runtime" / group["name"] / "run_eval.py"
            self.assertEqual(hashlib.sha256(runner.read_bytes()).hexdigest(), group["runner_sha256"])
            self.assertNotEqual(group["runner_sha256"], group["evaluated_runner_sha256"])

    def test_empty_duplicate_missing_and_cross_group_datasets_rejected(self):
        variants = []
        item = copy.deepcopy(self.protocol); item["groups"][0]["datasets"] = []; variants.append(item)
        item = copy.deepcopy(self.protocol); item["groups"][0]["datasets"].append(item["groups"][0]["datasets"][0]); variants.append(item)
        item = copy.deepcopy(self.protocol); item["groups"] = item["groups"][:1]; variants.append(item)
        item = copy.deepcopy(self.protocol); item["groups"][0]["name"] = "other"; variants.append(item)
        item = copy.deepcopy(self.protocol); item["groups"][0]["datasets"][0] = item["groups"][1]["datasets"][0]; variants.append(item)
        for item in variants:
            with self.subTest(item=item):
                with self.assertRaises(ValueError):
                    submit_hf.validate_protocol(item)

    def test_dry_run_rejects_empty_group_before_packaging(self):
        invalid = copy.deepcopy(self.protocol)
        invalid["groups"][0]["datasets"] = []
        original = Path.read_text

        def read(path, *args, **kwargs):
            if path == HERE / "protocol.json":
                return json.dumps(invalid)
            return original(path, *args, **kwargs)

        with patch.object(Path, "read_text", read), patch.object(sys, "argv", ["submit_hf.py", "--dry-run"]):
            with self.assertRaisesRegex(ValueError, "dataset group"):
                submit_hf.main()

    def test_image_digest_and_mutable_reference_are_distinct(self):
        digest = "sha256:" + "0" * 64
        identity = submit_hf.image_identity("registry.example/org/model@" + digest)
        self.assertEqual(identity["digest"], digest)
        self.assertTrue(identity["immutable"])
        self.assertFalse(submit_hf.image_identity("hf.co/spaces/example/eval")["immutable"])
        for image in ("image@sha256:bad", "image with spaces", "https://registry.example/image"):
            with self.assertRaises(ValueError):
                submit_hf.image_identity(image)

    def test_shell_dry_run_and_invalid_arguments(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        normal = subprocess.run(["bash", str(HERE / "submit_jobs.sh"), "--dry-run"], env=env, capture_output=True, text=True)
        self.assertEqual(normal.returncode, 0, normal.stderr)
        self.assertEqual(json.loads(normal.stdout)["jobs_submitted"], 0)
        for args in (["--dry-run", "--invalid-extra-flag"], ["--dry-run", "extra"],
                     ["--image"], ["--check-online"], ["--dry-run", "--dry-run"]):
            result = subprocess.run(["bash", str(HERE / "submit_jobs.sh"), *args], env=env, capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0, args)


def done():
    return SimpleNamespace(id="saved-job", status=SimpleNamespace(stage="COMPLETED"))


class StatusTests(unittest.TestCase):
    def observe(self, events, max_errors=3):
        api = SimpleNamespace(inspect_job=unittest.mock.Mock(side_effect=events))
        sleeps = []
        receipt = {"id": "saved-job", "namespace": "example"}
        job = job_status.wait_for_job(api, receipt, "receipt.json", "resume-command",
                                     max_errors=max_errors, poll_interval=0, sleep=sleeps.append)
        return job, api.inspect_job.call_count, sleeps

    def error(self, code):
        exc = RuntimeError("simulated status error")
        exc.response = SimpleNamespace(status_code=code)
        return exc

    def test_429_5xx_and_network_errors_recover(self):
        for exc in (self.error(429), self.error(503), ConnectionError("offline")):
            job, calls, sleeps = self.observe([exc, done()])
            self.assertEqual(calls, 2)
            self.assertEqual(len(sleeps), 1)

    def test_permanent_4xx_does_not_retry(self):
        api = SimpleNamespace(inspect_job=unittest.mock.Mock(side_effect=self.error(403)))
        with self.assertRaisesRegex(RuntimeError, "example/saved-job.*resume-command"):
            job_status.wait_for_job(api, {"id": "saved-job", "namespace": "example"},
                                    "receipt.json", "resume-command", sleep=lambda _: self.fail("must not sleep"))
        self.assertEqual(api.inspect_job.call_count, 1)

    def test_retry_budget_and_recovery_message(self):
        api = SimpleNamespace(inspect_job=unittest.mock.Mock(side_effect=self.error(500)))
        with self.assertRaisesRegex(RuntimeError, "Receipt:.*Job:.*Resume observation:"):
            job_status.wait_for_job(api, {"id": "saved-job", "namespace": "example"},
                                    "receipt.json", "resume-command", max_errors=3, poll_interval=0, sleep=lambda _: None)
        self.assertEqual(api.inspect_job.call_count, 3)

    def test_successful_query_resets_error_budget(self):
        running = SimpleNamespace(status=SimpleNamespace(stage="RUNNING"))
        job, calls, _ = self.observe([self.error(500), running, self.error(500), done()], max_errors=2)
        self.assertEqual(calls, 4)

    def test_terminal_failure_does_not_submit(self):
        api = SimpleNamespace(inspect_job=lambda **_: SimpleNamespace(status=SimpleNamespace(stage="ERROR")))
        with self.assertRaisesRegex(RuntimeError, "No replacement Job was submitted"):
            job_status.wait_for_job(api, {"id": "saved-job", "namespace": "example"}, "receipt.json", "resume")


class LauncherTests(unittest.TestCase):
    def test_saved_receipt_resumes_without_second_submission(self):
        import huggingface_hub
        import httpx
        protocol = json.loads((HERE / "protocol.json").read_text())
        image = "registry.example/org/model@sha256:" + "0" * 64
        index = {"complete": True, "model_revision": protocol["model_revision"],
                 "datasets": [{"dataset": d["name"]} for g in protocol["groups"] for d in g["datasets"]],
                 "vcb_manifest": "run/vcb.jsonl"}
        api = SimpleNamespace(whoami=lambda: {"name": "example"}, bucket_info=lambda _: None,
                              model_info=lambda *a, **kw: None, inspect_job=lambda **kw: done(),
                              list_bucket_tree=lambda *a, **kw: [SimpleNamespace(path="run/RUN-SUMMARY.json")])
        response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: index)
        submitted = unittest.mock.Mock(return_value=SimpleNamespace(stdout='{"id":"saved-job"}\n'))
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(huggingface_hub, "HfApi", return_value=api), \
                patch.object(huggingface_hub, "get_token", return_value="unit-test-secret"), \
                patch.object(httpx, "get", return_value=response), \
                patch.object(submit_hf.shutil, "which", return_value="hf"), \
                patch.object(submit_hf.subprocess, "run", submitted), \
                patch.dict(os.environ, {"RESULTS_BUCKET": "example/results"}), \
                patch.object(sys, "argv", ["submit_hf.py", "--image", image, "--output-dir", directory]):
            submit_hf.main()
            submit_hf.main()
            self.assertEqual(submitted.call_count, 1)
            receipt = json.loads((Path(directory) / "asr-job.json").read_text())
            self.assertTrue(receipt["image"]["immutable"])
            self.assertEqual(receipt["image"]["reference"], image)
            self.assertIn(image, submitted.call_args.args[0])

    def test_uncertain_existing_submission_never_resubmits(self):
        import huggingface_hub
        api = SimpleNamespace(whoami=lambda: {"name": "example"}, bucket_info=lambda _: None,
                              model_info=lambda *a, **kw: None)
        image = "registry.example/org/model@sha256:" + "0" * 64
        with tempfile.TemporaryDirectory() as directory, \
                patch.object(huggingface_hub, "HfApi", return_value=api), \
                patch.object(huggingface_hub, "get_token", return_value="unit-test-secret"), \
                patch.object(submit_hf.shutil, "which", return_value="hf"), \
                patch.object(submit_hf.subprocess, "run") as submit, \
                patch.dict(os.environ, {"RESULTS_BUCKET": "example/results"}), \
                patch.object(sys, "argv", ["submit_hf.py", "--image", image, "--output-dir", directory]):
            (Path(directory) / "asr-submit-intent.json").write_text("{}")
            with self.assertRaisesRegex(RuntimeError, "reconcile"):
                submit_hf.main()
            submit.assert_not_called()


class EnvironmentTests(unittest.TestCase):
    def test_missing_python_rejected(self):
        with patch.object(check_environment.shutil, "which", side_effect=lambda name: None):
            with self.assertRaisesRegex(SystemExit, "Missing python3"):
                check_environment.main()

    def test_different_python_environments_rejected(self):
        responses = [SimpleNamespace(returncode=0, stdout=json.dumps({"prefix": prefix, "version": [3, 12, 15]}))
                     for prefix in ("/one", "/two")]
        with patch.object(check_environment.shutil, "which", side_effect=lambda name: name), \
                patch.object(check_environment.subprocess, "run", side_effect=responses):
            with self.assertRaisesRegex(SystemExit, "same Python"):
                check_environment.main()


if __name__ == "__main__":
    unittest.main()
