"""Exercise local Modal boundaries without using cloud credentials or GPUs."""
import json
import subprocess
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import MagicMock, patch
from zipfile import ZipFile

from PIL import Image

import assets
from cloud import modal_runner
import jobs
import modal_runtime
import modal_storage
import webui


JOB = "lora-anima-20261230-000000-123456789abc"


class ModalWebTests(TestCase):
    def setUp(self):
        self.client = webui.app.test_client()
        self.cfg = jobs.defaults("modal") | modal_storage.model_defaults()["anima"]

    def post(self, endpoint, **data):
        return self.client.post("/api/" + endpoint + "?provider=modal", base_url=webui.URL,
                                headers={"Origin": webui.URL}, json=data)

    def test_independent_accounts(self):
        with patch.object(assets, "api", MagicMock()) as kaggle, patch.object(modal_runtime, "account", return_value={"username": "m"}):
            kaggle.get_config_value.side_effect = SystemExit(1)
            result = self.client.get("/api/accounts", base_url=webui.URL).json
            self.assertEqual(result["kaggle"]["username"], "")
            self.assertEqual(result["modal"]["username"], "m")
        self.assertEqual(self.post("preview", cfg=jobs.defaults()).status_code, 400)
        self.assertEqual(self.post("preview", cfg=self.cfg).status_code, 200)

    def test_older_anima_entry_stays_available_without_auto_retention(self):
        self.enterContext(patch.object(modal_runtime, "workspace", return_value="studio"))
        self.enterContext(patch.object(modal_runtime, "image_names", return_value=set(modal_runtime.IMAGES.values())))
        volumes = self.enterContext(patch("modal.Volume"))
        volumes.objects.list.return_value = [SimpleNamespace(name=n) for n in modal_runtime.VOLUMES]
        function = self.enterContext(patch("modal.Function"))
        lookup = self.enterContext(patch("modal.App.lookup"))
        lookup.return_value.get_tags.return_value = {}
        old = self.client.get("/api/environment?provider=modal", base_url=webui.URL).json
        self.assertTrue(old["ready"])
        self.assertFalse(old["anima_auto"])
        lookup.return_value.get_tags.return_value = {modal_runtime.ANIMA_AUTO_TAG: "auto"}
        self.assertTrue(modal_runtime.environment("anima")["anima_auto"])
        function.from_name.return_value.remote.assert_not_called()

    def test_browser_login_and_reauthorization(self):
        run = self.enterContext(patch("webui.subprocess.run"))
        run.return_value.returncode = 0
        kaggle = self.enterContext(patch.object(assets, "api", MagicMock()))
        kaggle.get_config_value.return_value = "existing"
        self.assertTrue(self.post("login", provider="kaggle").json["ok"])
        run.assert_not_called()
        self.assertTrue(self.post("login", provider="kaggle", force=True).json["ok"])
        self.assertEqual(run.call_args.args[0][-4:], ["kaggle", "auth", "login", "--force"])
        kaggle.authenticate.assert_called_once()
        with patch.object(modal_runtime, "account", side_effect=[{"username": ""}, {"username": "new"}]), \
                patch.object(modal_runtime, "refresh_login") as refresh:
            self.assertTrue(self.post("login", provider="modal").json["ok"])
            self.assertEqual(run.call_args.args[0][-3:], ["modal", "token", "new"])
            self.assertEqual(run.call_args.kwargs["stdout"], subprocess.DEVNULL)
            self.assertEqual(run.call_args.kwargs["stderr"], subprocess.DEVNULL)
            refresh.assert_called_once()

    def test_login_rejects_overlap_and_releases_lock_after_timeout(self):
        with patch("webui.subprocess.run", side_effect=subprocess.TimeoutExpired("login", 300)) as run:
            with webui.transfers:
                self.assertEqual(self.post("login", provider="modal", force=True).status_code, 400)
                run.assert_not_called()
            self.assertIn("超时", self.post("login", provider="modal", force=True).json["error"])
            self.assertFalse(webui.transfers.locked())

    def test_modal_pairing_only_visible_during_matching_login(self):
        def pairing(login_id):
            return self.post("login/pairing", login_id=login_id).json

        def output():
            yield "Open the authorization URL in your browser\n"
            yield "Enter this code: TEST-1234\r\n"
            yield "Do not forward other output\n"
            drained.set()

        def wait(timeout=None):
            if timeout is None:  # Reaping a timed-out process
                return -1
            self.assertTrue(drained.wait(2))
            self.assertEqual(pairing("another"), {"code": ""})
            self.assertEqual(pairing("current"), {"code": "TEST-1234"})
            if expire:
                raise subprocess.TimeoutExpired("login", timeout)
            return 0

        for expire in (False, True):
            drained = Event()
            with self.subTest(expire=expire), patch("webui.subprocess.Popen") as popen, \
                    patch.object(modal_runtime, "refresh_login"), \
                    patch.object(modal_runtime, "account", return_value={"username": "new"}):
                process = popen.return_value.__enter__.return_value
                process.stdout = output()
                process.wait.side_effect = wait
                process.poll.return_value = None if expire else 0
                response = self.post("login", provider="modal", force=True, login_id="current")
                self.assertEqual(popen.call_args.args[0][-3:], ["modal", "token", "new"])
                self.assertEqual(popen.call_args.kwargs["stderr"], subprocess.DEVNULL)
                if expire:
                    process.kill.assert_called_once()
                    self.assertIn("超时", response.json["error"])
                else:
                    self.assertTrue(response.json["ok"])
                self.assertEqual(pairing("current"), {"code": ""})
                self.assertFalse(webui.transfers.locked())

    def test_confirmation_workspace_and_current_cost_required(self):
        q = dict(username="studio", rates=dict(L4=2, cpu=.05, memory=.01), remaining=4)
        params = dict(cfg=self.cfg, workspace="studio", estimated_cost=4.52, confirm="MODAL")
        with patch.object(modal_runtime, "quota", return_value=q), patch("modal_jobs.submit", return_value={}) as submit:
            for bad in (dict(confirm="T4"), dict(workspace="other"), dict(estimated_cost=4), {}):
                self.assertEqual(self.post("submit", **(params | bad)).status_code, 400)
            submit.assert_not_called()
            self.assertEqual(self.post("submit", **params, allow_overage=True).status_code, 200)
            submit.assert_called_once_with(self.cfg, 4.52, expected_workspace="studio")

    def test_local_selection_and_staging(self):
        root = Path(self.enterContext(TemporaryDirectory())).resolve()
        for stem in ("selected", "excluded"):
            Image.new("RGB", (4, 4)).save(root / (stem + ".png"))
            (root / (stem + ".txt")).write_text("example", encoding="utf8")
        self.enterContext(patch.object(assets, "_scans", {}))
        scan = self.post("scan", path=str(root), kind="data").json
        files = [dict(path=self.cfg[k], bytes=1) for k in ("pretrained_model_name_or_path", "qwen3", "vae")]
        with patch.object(modal_storage, "volume") as vol, patch.object(modal_storage, "models", return_value=files):
            selection = self.post("select-input", token=scan["token"], paths=["selected.png"]).json
            self.assertEqual(selection["image_sizes"], [[4, 4, 0, 1]])
            self.cfg["data_ref"] = selection["ref"]
            vol.assert_not_called()
            self.assertEqual(modal_storage.stage(self.cfg, JOB), 1)
            vol.assert_called_once_with("lora-inputs")
            batch = vol.return_value.batch_upload.return_value.__enter__.return_value
            self.assertEqual([c.args[1] for c in batch.put_file.call_args_list],
                             [f"/{JOB}/selected.png", f"/{JOB}/selected.txt"])
            (root / "selected.txt").write_text("new caption", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "已更改"):
                modal_storage.stage(self.cfg, JOB)
            self.assertEqual(batch.put_file.call_count, 2)

    def test_zip_count_before_upload_and_after_reselect(self):
        self.enterContext(patch.object(assets, "_scans", {}))
        path = Path(self.enterContext(TemporaryDirectory())).resolve() / "train.zip"
        with ZipFile(path, "w") as archive:
            for stem in ("a", "images/3_high/b", "images/3_high/c", "images/other/d",
                         "images/1_low/e", ".ignored/f", "__MACOSX/g"):
                image = BytesIO()
                Image.new("RGB", (12, 8) if stem.endswith(("/c", "/d")) else (8, 12)).save(image, "WEBP")
                archive.writestr(stem + ".webp", image.getvalue())
                archive.writestr(stem + ".txt", "caption")
        scan = self.post("scan", path=str(path), kind="data").json
        with patch.object(modal_storage, "volume") as vol:
            choice = self.post("select-input", token=scan["token"], paths=[path.name]).json
            ref = choice.pop("ref")
            self.assertEqual(choice["count"], 5)
            self.assertEqual(choice["zip_stats"], dict(fixed_samples=7, default_count=2))
            self.assertCountEqual(choice["image_sizes"], [[8, 12, 4, 1], [12, 8, 3, 1]])
            with patch.object(ZipFile, "open", side_effect=AssertionError("reread ZIP images")):
                res = self.client.get("/api/training-inputs", query_string=dict(provider="modal", ref=ref),
                                      base_url=webui.URL)
            self.assertEqual(res.json["choices"], [choice])
            vol.assert_not_called()
        self.cfg.update(data_ref=ref, data_zip=True, train_data_dir=path.name)
        models = [dict(path=self.cfg[k], bytes=1) for k in ("pretrained_model_name_or_path", "qwen3", "vae")]
        with patch.object(modal_storage, "volume") as vol, patch.object(modal_storage, "models", return_value=models), \
                patch.object(ZipFile, "open", side_effect=AssertionError("reread ZIP images")):
            self.assertEqual(modal_storage.stage(self.cfg, JOB), 5)
            batch = vol.return_value.batch_upload.return_value.__enter__.return_value
            batch.put_file.assert_called_once_with(path, f"/{JOB}/{path.name}")

    def test_unreadable_size_keeps_zip_count_without_partial_dimensions(self):
        self.enterContext(patch.object(assets, "_scans", {}))
        path = Path(self.enterContext(TemporaryDirectory())).resolve() / "train.zip"
        with ZipFile(path, "w") as archive:
            image = BytesIO()
            Image.new("RGB", (8, 12)).save(image, "JPEG")
            archive.writestr("a.jpg", image.getvalue())
            archive.writestr("2_high/b.png", b"image")
        scan = assets.scan_local(str(path), "data")
        choice = modal_storage.select_input(scan["token"], [path.name])
        self.assertEqual(choice["zip_stats"], dict(fixed_samples=2, default_count=1))
        self.assertEqual(choice["image_sizes"], [])

    def test_worker_cleanup_and_checkpoint_survive_training_error(self):
        for failed in (False, True):
            with self.subTest(failed=failed), TemporaryDirectory() as tmp:
                root = Path(tmp)
                source = root / "inputs" / JOB
                source.mkdir(parents=True)
                (source / "test.txt").touch()
                other = root / "inputs/other"
                other.mkdir()
                inputs, outputs, checkpoints = MagicMock(), MagicMock(), MagicMock()
                args = ("anima", JOB, self.cfg, jobs._plan(self.cfg), "fc-one", inputs, outputs, checkpoints, root)

                def run(cfg, plan, sources, work, saved):
                    (saved / "step.safetensors").touch()
                    if failed:
                        raise RuntimeError("test failure")

                with patch.object(modal_runner, "_launch", side_effect=run) as launch:
                    if failed:
                        with self.assertRaisesRegex(RuntimeError, "test failure"):
                            modal_runner.execute(*args)
                    else:
                        modal_runner.execute(*args)
                    status = json.loads((root / "outputs" / JOB / "status.json").read_text("utf8"))
                    self.assertEqual(status["state"], "ERROR" if failed else "COMPLETE")
                    self.assertFalse(source.exists())
                    self.assertTrue(other.exists())
                    self.assertTrue((root / "checkpoints" / JOB / "step.safetensors").exists())
                    checkpoints.commit.assert_called_once()
                    inputs.commit.assert_called_once()
                    if failed:
                        with self.assertRaisesRegex(RuntimeError, "中断"):
                            modal_runner.execute(*args)
                    else:
                        modal_runner.execute(*args)
                    launch.assert_called_once()
