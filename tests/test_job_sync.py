import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch

from requests import HTTPError

import job_sync
import jobs
import training


REF = "me/lora-anima-20261221-144403-012345abcdef"


def notebook(ref=REF, **extra):
    values = dict(ENGINE="anima", OUTPUT_NAME="sample", RUN_TRAINING=True,
                  INPUTS={"IMAGE_DIR": ("me/images", "."), "MODEL": ("me/models", "m.safetensors")},
                  PLAN={"settings": {}}, **extra)
    source = [f"{k} = {v!r}\n" for k, v in values.items()] + ["SETTINGS = PLAN['settings']\n"]
    cell = dict(id="parameters", cell_type="code", source=source)
    return SimpleNamespace(metadata=SimpleNamespace(ref=ref, is_private=True),
                           blob=SimpleNamespace(source=json.dumps(dict(cells=[cell]))))


class JobSyncChecks(TestCase):
    def setUp(self):
        base = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(jobs, "JOBS", base / "jobs"))
        self.enterContext(patch.object(jobs, "TEMPLATE", base / "template"))
        self.api = MagicMock()
        self.api.get_config_value.return_value = "me"
        self.enterContext(patch.dict(sys.modules, {"kaggle": SimpleNamespace(api=self.api)}))
        self.get = self.api.build_kaggle_client.return_value.__enter__.return_value.kernels.kernels_api_client.get_kernel
        self.row = SimpleNamespace(ref=REF, is_private=False, current_version_number=0)
        self.api.kernels_list.return_value = [self.row]

    def test_paginated_discovery_keeps_pinned_version_and_local_failures(self):
        existing = REF.replace("144403", "144401")
        jobs._save(dict(ref=existing, version=3, rejected=True, state="ERROR", created=""))
        first = [SimpleNamespace(ref=f"me/other-{i}") for i in range(98)]
        first += [SimpleNamespace(ref=REF.replace("me/", "other/")), SimpleNamespace(ref=existing)]
        self.api.kernels_list.side_effect = [first, [self.row], [self.row]]
        self.get.return_value = notebook()
        result = job_sync.sync()
        self.assertFalse(result["warning"])
        job, original = result["jobs"]
        self.assertEqual((original["version"], original["rejected"]), (3, True))
        self.assertEqual((job["created"], job["name"]), ("2026-12-21T14:44:03+00:00", "sample"))
        self.assertNotIn("cfg", job)
        self.assertNotIn("checkpoint_ref", job)
        self.assertEqual(jobs._version(jobs._lookup(REF)), REF + "/1")
        self.assertEqual(self.get.call_args.args[0].version_label, "v1")
        self.api.kernels_list.assert_called_with(mine=True, page=2, page_size=100)
        self.assertEqual(job_sync.sync(), result)
        self.get.assert_called_once()

    def test_config_restore_and_offline_cache(self):
        cfg = jobs.defaults() | dict(output_name="sample", checkpoint_sync=True)
        nb, _ = jobs._generate(cfg, REF, count=8, timeout_seconds=7200)
        self.get.return_value = SimpleNamespace(metadata=SimpleNamespace(ref=REF, is_private=True),
                                                blob=SimpleNamespace(source=json.dumps(nb)))
        result = job_sync.sync()
        self.assertFalse(result["warning"])
        job, = result["jobs"]
        self.assertEqual((job["cfg"], job["count"], job["timeout_seconds"]), (cfg, 8, 7200))
        self.assertEqual(job["checkpoint_ref"], REF + "-ckpt")
        self.api.kernels_list.side_effect = ConnectionError()
        offline = job_sync.sync()
        self.assertTrue(offline["warning"])
        self.assertEqual(offline["jobs"], [job])

    def test_deleted_notebook_leaves_list_and_recovers_original_record(self):
        job = dict(ref=REF, engine="anima", version=3, state="ERROR", created="", cfg=jobs.defaults())
        jobs._save(job)
        self.api.kernels_list.return_value = []

        def denied(ref):
            try:
                raise HTTPError(response=SimpleNamespace(status_code=403))
            except HTTPError:
                raise ValueError("Cannot access kernel")

        self.api.kernels_status.side_effect = denied
        self.assertEqual(job_sync.sync(), dict(jobs=[], warning=""))
        self.api.kernels_status.assert_called_once_with(REF)
        jobs._save(job | dict(state="RUNNING"))  # Late result from a previous refresh.
        self.assertEqual(jobs.list_jobs(), [])
        self.assertEqual(job_sync.sync()["jobs"], [])
        self.api.kernels_status.assert_called_once()
        self.api.kernels_list.return_value = [self.row]
        self.api.kernels_status.side_effect = None
        self.assertEqual(job_sync.sync()["jobs"], [job])
        self.get.assert_not_called()

    def test_delete_requires_confirmation_and_checks_latest_version(self):
        import webui

        client = webui.app.test_client()
        def post(**data):
            return client.post("/api/jobs/delete", base_url=webui.URL, headers={"Origin": webui.URL}, json=data)

        job = dict(ref=REF, engine="anima", version=3, state="COMPLETE", created="")
        jobs._save(job)
        self.assertEqual(post(ref=REF).status_code, 400)
        self.assertEqual(post(ref=REF, confirm=1).status_code, 400)
        self.assertEqual(post(ref=REF.replace("me/", "other/"), confirm=True).status_code, 400)
        self.assertEqual(post(ref=REF + "/3", confirm=True).status_code, 400)
        self.api.kernels_status.assert_not_called()
        self.api.kernels_status.return_value.status.name = "RUNNING"
        self.assertEqual(post(ref=REF, confirm=True).status_code, 400)
        self.api.kernels_status.assert_called_once_with(REF)
        self.api.kernels_delete.assert_not_called()
        self.assertEqual(jobs.list_jobs(), [job])

        self.api.kernels_status.return_value.status.name = "COMPLETE"
        self.assertEqual(post(ref=REF, confirm=True).get_json(), {"ok": True})
        self.api.kernels_delete.assert_called_once_with(REF, no_confirm=True)
        self.assertEqual(jobs.list_jobs(), [])
        self.api.kernels_status.side_effect = HTTPError(response=SimpleNamespace(status_code=404))
        self.assertEqual(job_sync.sync()["jobs"], [])  # The list still contains the deleted ref.
        self.assertEqual(post(ref=REF, confirm=True).status_code, 400)
        self.api.kernels_delete.assert_called_once()

    def test_delete_failure_preserves_record_and_rejected_job_is_local_only(self):
        job = dict(ref=REF, engine="anima", version=1, state="ERROR", created="")
        jobs._save(job)
        self.api.kernels_status.return_value.status.name = "ERROR"
        self.api.kernels_delete.side_effect = HTTPError()
        with self.assertRaises(HTTPError):
            job_sync.delete(REF)
        self.assertEqual(jobs.list_jobs(), [job])
        jobs._save(job | dict(rejected=True))
        job_sync.delete(REF)
        self.assertEqual(jobs.list_jobs(), [])
        self.api.kernels_status.assert_called_once_with(REF)
        self.api.kernels_delete.assert_called_once_with(REF, no_confirm=True)

    def test_only_reconcile_after_complete_list_and_confirmed_absence(self):
        job = dict(ref=REF, engine="anima", version=1, state="COMPLETE", created="")
        jobs._save(job)
        first = [SimpleNamespace(ref=f"me/other-{i}") for i in range(100)]
        self.api.kernels_list.side_effect = [first, ConnectionError(), None]
        for _ in range(2):
            result = job_sync.sync()
            self.assertTrue(result["warning"])
            self.assertEqual(result["jobs"], [job])
        self.api.kernels_status.assert_not_called()
        self.api.kernels_list.side_effect = None
        self.api.kernels_list.return_value = []
        self.assertEqual(job_sync.sync()["jobs"], [job])  # Still accessible by ref.
        for error in (ConnectionError(), HTTPError(response=SimpleNamespace(status_code=401)),
                      HTTPError(response=SimpleNamespace(status_code=500))):
            self.api.kernels_status.side_effect = error
            result = job_sync.sync()
            self.assertTrue(result["warning"])
            self.assertEqual(result["jobs"], [job])
        self.api.kernels_status.side_effect = HTTPError(response=SimpleNamespace(status_code=404))
        self.assertEqual(job_sync.sync()["jobs"], [])

    def test_absent_local_submission_records_are_preserved(self):
        rejected = dict(ref=REF, engine="anima", rejected=True, state="ERROR", created="")
        pending = dict(ref=REF.replace("144403", "144404"), engine="anima", state="UNKNOWN", created="")
        jobs._save(rejected)
        jobs._save(pending)
        self.api.kernels_list.return_value = []
        self.assertCountEqual(job_sync.sync()["jobs"], [rejected, pending])
        self.api.kernels_status.assert_not_called()

    def test_moss_step_config_restores_without_checkpoint_sync(self):
        ref = self.row.ref = REF.replace("anima", "moss")
        cfg = jobs.normalize(dict(engine="moss", model_ref="me/models", data_ref="me/images",
                                  advanced={"max_train_steps": 7}, **training.MOSS_FILES))
        nb, _ = jobs._generate(cfg, ref, count=3, timeout_seconds=900)
        self.get.return_value = SimpleNamespace(metadata=SimpleNamespace(ref=ref, is_private=True),
                                                blob=SimpleNamespace(source=json.dumps(nb)))
        result = job_sync.sync()
        self.assertFalse(result["warning"])
        job, = result["jobs"]
        self.assertEqual(job["cfg"], cfg)
        self.assertNotIn("checkpoint_ref", job)

    def test_untrusted_source_is_not_executed_and_other_jobs_still_sync(self):
        bad_ref = REF.replace("144403", "144402")
        marker = jobs.JOBS.parent / "executed"
        invalid = notebook(bad_ref)
        invalid.blob.source = invalid.blob.source.replace("'sample'", f"open({marker.as_posix()!r}, 'w')")
        self.api.kernels_list.return_value = [SimpleNamespace(ref=bad_ref), self.row]
        self.get.side_effect = [invalid, notebook(CHECKPOINT_REF="other/run-ckpt")]
        result = job_sync.sync()
        self.assertFalse(marker.exists())
        self.assertTrue(result["warning"])
        job, = result["jobs"]
        self.assertEqual(job["ref"], REF)
        self.assertNotIn("checkpoint_ref", job)
