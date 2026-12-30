"""Exercise Dataset deletion with a fake Kaggle account and file inventory."""
import sys
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch


class DatasetManagerChecks(TestCase):
    def setUp(self):
        self.api = Mock()
        self.api.get_config_value.return_value = "me"
        self.enterContext(patch.dict(sys.modules, {"kaggle": SimpleNamespace(api=self.api)}))
        import dataset_manager as manager
        import webui

        self.manager = manager
        self.enterContext(patch.object(webui.zip_passwords, "save"))
        self.client = webui.app.test_client()
        self.url = webui.URL
        self.jobs = self.enterContext(patch.object(manager.jobs, "list_jobs", return_value=[]))
        self.inventory = {"me/images": ["img/a.png", "img/a.txt"], "other/data": ["img.png"]}
        self.enterContext(patch.object(manager.assets, "list_sources",
                                       side_effect=lambda: [dict(ref=r) for r in self.inventory]))
        self.files = self.enterContext(patch.object(manager.assets, "source_files",
                                      side_effect=lambda ref: [dict(path=p) for p in self.inventory[ref]]))

    def post(self, ref, **data):
        return self.client.post("/api/datasets/delete", base_url=self.url, headers={"Origin": self.url},
                                json=dict(ref=ref, **data))

    def test_delete_rechecks_account_and_current_files(self):
        self.assertEqual(self.manager.list_datasets(), [
            dict(ref="me/images", kind="训练集", high_risk=False, in_use=False, error="")])
        self.assertEqual(self.post("me/images").status_code, 400)
        self.assertEqual(self.post("other/data", confirm=True, typed_ref="other/data").status_code, 400)
        self.inventory["me/images"].append("weights/model.SAFETENSORS")
        for typed in ("", "images", "me/images ", "other/images"):
            self.assertEqual(self.post("me/images", confirm=True, typed_ref=typed).status_code, 400)
        self.api.dataset_delete.assert_not_called()
        self.assertEqual(self.post("me/images", confirm=True, typed_ref="me/images").get_json(), {"ok": True})
        self.api.dataset_delete.assert_called_once_with("me", "images", no_confirm=True)

    def test_environment_variants_and_checkpoints(self):
        self.inventory.update({
            "me/lora-next-runtime-123456789abc": [], "me/moss-runtime-123456789abc": [],
            "me/moss-t4-kernels-123456789abc": [], "me/renamed": ["env-manifest.json"],
            "me/job-ckpt": ["lora-000001.safetensors", "sha256-" + "1" * 64 + ".txt"],
            "me/weights-ckpt": ["lora.safetensors"],
        })
        items = {item["ref"]: item for item in self.manager.list_datasets()}
        self.assertEqual(items["me/job-ckpt"]["kind"], "中途权重")
        self.assertEqual(items["me/weights-ckpt"]["kind"], "模型权重")
        for ref, item in items.items():
            if ref not in ("me/images", "me/job-ckpt"):
                self.assertTrue(item["high_risk"])
                self.assertEqual(self.post(ref, confirm=True).status_code, 400)
        self.api.dataset_delete.assert_not_called()

    def test_unreadable_inventory_and_active_inputs_cannot_be_deleted_by_plain_confirmation(self):
        self.files.side_effect = ConnectionError()
        self.assertTrue(self.manager.list_datasets()[0]["error"])
        self.assertEqual(self.post("me/images", confirm=True, typed_ref="me/images").status_code, 400)
        self.files.side_effect = None
        self.files.return_value = [dict(path="1.png")]
        self.jobs.return_value = [dict(engine="anima", state="RUNNING", ref="me/test-run",
                                       cfg={"data_ref": "me/images"})]
        self.assertTrue(self.manager.list_datasets()[0]["in_use"])
        self.assertEqual(self.post("me/images", confirm=True).status_code, 400)
        self.api.dataset_delete.assert_not_called()
        self.jobs.return_value = []
        self.api.dataset_delete.return_value = False
        self.assertEqual(self.post("me/images", confirm=True).status_code, 400)
        self.api.dataset_delete.assert_called_once_with("me", "images", no_confirm=True)
