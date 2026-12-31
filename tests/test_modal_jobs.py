"""Exercise the job lifecycle with no network, credentials or GPU."""
import json
from datetime import datetime, timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

import modal

import jobs
import modal_jobs as mj


class Volume:
    def __init__(self):
        self.files = {}

    def batch_upload(self, *, force):
        manager = MagicMock()
        manager.__enter__.return_value.put_file.side_effect = lambda data, path: self.files.update({path: data.read()})
        return manager

    def read_file(self, path):
        if path not in self.files:
            raise FileNotFoundError(path)
        data = self.files[path]
        yield data[:12]
        yield data[12:]

    def listdir(self, path, recursive=False):
        if path == "/":
            return [SimpleNamespace(path=name) for name in {p.split("/")[1] for p in self.files}]
        return [SimpleNamespace(path=p.lstrip("/"), type=SimpleNamespace(name="FILE"), size=len(data))
                for p, data in self.files.items() if p.startswith(path + "/")]

    def remove_file(self, path, recursive):
        self.files = {p: data for p, data in self.files.items() if not p.startswith(path + "/")}


class ModalJobTests(TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.enterContext(patch.object(mj, "JOBS", root / "cache"))
        self.enterContext(patch.multiple(jobs, ROOT=root, OUTPUT=root / "output"))
        self.owner = self.enterContext(patch.object(mj.runtime, "workspace", return_value="studio"))
        self.out, self.checkpoints = Volume(), Volume()
        vols = {"lora-outputs": self.out, "lora-checkpoints": self.checkpoints}
        self.enterContext(patch.object(mj.storage, "volume", side_effect=vols.__getitem__))
        self.stage = self.enterContext(patch.object(mj.storage, "stage", return_value=6))
        self.cleanup = self.enterContext(patch.object(mj.storage, "cleanup", return_value=True))
        self.function = self.enterContext(patch.object(modal, "Function")).from_name.return_value
        self.function.with_options.return_value.object_id = "fu-job"
        self.call = self.enterContext(patch.object(modal, "FunctionCall")).from_id.return_value
        self.call.object_id = "fc-single"
        self.node = SimpleNamespace(function_name=mj.runtime.FUNCTIONS["anima"], function_call_id="fc-single",
                                    status=SimpleNamespace(name="PENDING"), task_id="ta-one")
        self.call.get_call_graph.return_value = [self.node]
        self.spawn = self.function.with_options.return_value.spawn
        self.spawn.return_value = self.call
        self.cfg = jobs.defaults("modal") | dict(data_ref="local/scan-token", model_ref="lora-models",
            pretrained_model_name_or_path="anima/model.safetensors", vae="anima/vae.safetensors",
            qwen3="anima/text.safetensors")

    def submit(self):
        return mj.submit(self.cfg, 4.68, expected_workspace="studio")

    def test_single_call_and_duplicate_suppression(self):
        job = self.submit()
        self.assertEqual(job["state"], "QUEUED")
        job_id, cfg, plan = self.spawn.call_args.args
        self.function.with_options.assert_called_once_with(cpu=2, memory=16384, gpu="L4", timeout=7200,
                                                           env={"STUDIO_JOB_ID": job_id})
        self.assertEqual(job["function_id"], "fu-job")
        self.assertEqual(job["ref"], "modal/" + job_id)
        self.assertEqual(cfg["data_ref"], "")
        self.assertEqual(cfg["train_batch_size"], 8)
        self.assertEqual(plan["settings"]["mixed_precision"], "bf16")
        self.assertNotIn("scan-token", json.dumps(mj.list_jobs()))
        self.assertNotIn(b"scan-token", self.out.files[f"/{job_id}/job.json"])
        self.assertEqual(mj.status(job["ref"])["state"], "RUNNING")
        self.cfg["data_ref"] = "local/new-scan"
        with self.assertRaisesRegex(ValueError, "同一配置"):
            self.submit()
        self.assertEqual(self.spawn.call_count, 1)
        self.assertEqual(self.stage.call_count, 1)

    def test_recover_lost_response_and_sync_to_empty_cache(self):
        self.spawn.side_effect = ConnectionError()
        with self.assertRaisesRegex(RuntimeError, "尚未确认"):
            self.submit()
        self.cleanup.assert_not_called()
        job_id = self.spawn.call_args.args[0]
        self.out.files[f"/{job_id}/status.json"] = b'{"state":"RUNNING","call_id":"fc-single"}'
        with patch.object(mj, "JOBS", mj.JOBS.parent / "other"):
            job, = mj.sync()["jobs"]
            self.assertEqual(mj.status(job["ref"])["call_id"], "fc-single")
            mj.cancel(job["ref"])
            self.call.cancel.assert_called_once_with(terminate_containers=True)
            self.cleanup.assert_not_called()
            self.node.status.name = "TERMINATED"
            self.assertEqual(mj.status(job["ref"])["state"], "CANCEL_ACKNOWLEDGED")
            mj.sync()
            self.cleanup.assert_called_once_with(job_id)

    def test_native_and_sampled_metrics_are_separate(self):
        self.enterContext(patch.object(mj, "_native_metrics", wraps=mj._native_metrics.__wrapped__))
        self.cfg["advanced"]["ui_custom_params"] = "max_train_steps = 20"
        job = self.submit()
        self.assertEqual(job["max_train_steps"], 20)
        root = "/" + mj._id(job["ref"]) + "/"
        self.out.files[root + "train.log"] = b'LORA_GPU {"step":5,"values":{"0/utilization":99,"0/clock":1200}}\n'
        start = datetime.fromisoformat(job["created"])
        def sample(value):
            return SimpleNamespace(points=[SimpleNamespace(time=start, value=value),
                                           SimpleNamespace(time=start + timedelta(minutes=1), value=None)])
        export = modal.Function.from_id.return_value.metrics.export
        export.return_value.series = dict(gpu_utilization_avg=sample(.85), gpu_memory_avg=sample(11.5),
                                          memory_usage_avg=sample(6), gpu_temperature_avg=sample(0))
        result = mj.metrics(job["ref"], "LORA_GPU ")
        modal.Function.from_id.assert_called_once_with(job["function_id"])
        self.assertEqual(result["native"], {"0/utilization": [(0, 85)], "0/memory_used": [(0, 11776)],
                                             "host/memory_used": [(0, 6144)], "0/temperature": [(0, 0)]})
        self.assertEqual(result["series"], {"0/clock": [(5, 1200)], "0/utilization": [(5, 99)]})
        export.side_effect = RuntimeError("unavailable")
        fallback = mj.metrics(job["ref"], "LORA_GPU ")
        self.assertIn("warning", fallback)
        self.assertEqual(fallback["series"], result["series"])

    def test_workspace_mismatch_and_unrelated_function(self):
        self.owner.return_value = "other"
        with self.assertRaisesRegex(ValueError, "工作区已变化"):
            self.submit()
        self.stage.assert_not_called()
        self.owner.return_value = "studio"
        ref = self.submit()["ref"]
        self.node.function_name = "unrelated"
        with self.assertRaisesRegex(ValueError, "入口不匹配"):
            mj.cancel(ref)
        self.owner.return_value = "other"
        self.assertEqual(mj.sync()["jobs"], [])
        with self.assertRaisesRegex(ValueError, "未找到"):
            mj.cancel(ref)
        self.call.cancel.assert_not_called()

    def test_deployed_module_name_with_running_worker_and_delayed_task_id(self):
        job = self.submit()
        self.node.function_name = "modal_app.train_anima"
        self.node.task_id = ""
        self.out.files[f"/{mj._id(job['ref'])}/status.json"] = b'{"state":"RUNNING","call_id":"fc-single"}'
        self.assertEqual(mj.status(job["ref"])["state"], "RUNNING")
        self.node.function_name = "modal_app.train_moss"
        with self.assertRaisesRegex(ValueError, "入口不匹配"):
            mj.status(job["ref"])

    def test_timeout_without_worker_and_retry_cleanup(self):
        job = self.submit()
        self.node.status.name = "TIMEOUT"
        self.cleanup.side_effect = [False, True]
        self.assertEqual(mj.status(job["ref"])["state"], "ERROR")
        restored, = mj.sync()["jobs"]
        self.assertTrue(restored["inputs_cleaned"])
        self.assertEqual(self.cleanup.call_count, 2)
        with patch.object(self.out, "listdir", side_effect=ConnectionError):
            result = mj.sync()
            self.assertTrue(result["warning"])
            self.assertEqual(result["jobs"], [restored])
        self.out.files.clear()
        self.assertEqual(mj.sync()["jobs"], [])

    def test_rejected_call_and_aborted_upload(self):
        self.stage.side_effect = ValueError("input changed")
        with self.assertRaisesRegex(ValueError, "input changed"):
            self.submit()
        self.assertFalse(mj.list_jobs())
        self.spawn.assert_not_called()
        self.stage.side_effect = None
        self.spawn.side_effect = modal.exception.InvalidError("rejected")
        with self.assertRaisesRegex(ValueError, "拒绝提交"):
            self.submit()
        rejected, = mj.list_jobs()
        self.assertEqual(rejected["state"], "ERROR")
        self.assertEqual(self.cleanup.call_count, 2)

    def test_output_checkpoint_isolation_metrics_deletion(self):
        ref = self.submit()["ref"]
        root = "/" + mj._id(ref) + "/"
        self.out.files[root + "train.log"] = (b'start\nLORA_GPU {"step":2,"values":{"busy":50}}\n'
                                              b'LORA_TB {"step":1,"values":{"loss":0.2}}\nfinished')
        self.out.files[root + "weights.safetensors"] = b"final"
        self.out.files[root + "../bad.txt"] = b"bad"
        self.checkpoints.files[root + "step/1.safetensors"] = b"checkpoint"
        self.checkpoints.files["/other/secret.pt"] = b"untouched"
        self.assertEqual(mj.metrics(ref, "LORA_GPU ")["series"], {"busy": [(2, 50)]})
        self.assertEqual(mj.logs(ref), 'start\nLORA_TB {"step":1,"values":{"loss":0.2}}\nfinished')
        with self.assertRaisesRegex(ValueError, "已经结束"):
            mj.delete(ref)
        self.assertEqual(mj.outputs(ref)["files"],
                         ["checkpoints/step/1.safetensors", "train.log", "weights.safetensors"])
        with self.assertRaises(ValueError):
            mj.download(ref, ["checkpoints/../other/secret.pt"])
        result = mj.download(ref, ["checkpoints/step/1.safetensors"])
        self.assertEqual((Path(result["path"]) / result["files"][0]).read_bytes(), b"checkpoint")
        self.out.files[root + "status.json"] = b'{"state":"COMPLETE","detail":""}'
        mj.delete(ref)
        self.assertFalse(mj.list_jobs())
        self.assertFalse(self.out.files)
        self.assertEqual(self.checkpoints.files, {"/other/secret.pt": b"untouched"})
