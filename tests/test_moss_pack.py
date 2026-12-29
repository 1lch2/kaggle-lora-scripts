"""Offline checks for the MOSS CPU builder and its private training runtime."""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tarfile
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

import nbformat

import moss_pack


class MossRuntimeChecks(TestCase):
    def setUp(self):
        self.root = Path(self.enterContext(TemporaryDirectory())).resolve()
        self.api = Mock()
        self.api.get_config_value.return_value = "me"
        self.api.kernels_push.return_value = SimpleNamespace(error="")
        self.sources = []
        self.files = []
        self.enterContext(patch.dict(sys.modules, {
            "kaggle": SimpleNamespace(api=self.api),
            "assets": SimpleNamespace(list_sources=lambda: self.sources, source_files=lambda ref: self.files),
        }))
        self.ref, self.dataset = moss_pack._identity()
        self.rev = moss_pack.env_pack._REV_PATTERN.search(moss_pack.INSTALL.read_text(encoding="utf8"))[1]

    def test_private_cpu_builder_and_reuse(self):
        with patch.object(moss_pack, "ROOT", self.root), patch.object(moss_pack.env_pack, "_existing", return_value=None):
            self.assertEqual(moss_pack.build()["state"], "QUEUED")
        folder = Path(self.api.kernels_push.call_args.args[0])
        meta = json.loads((folder / "kernel-metadata.json").read_text())
        self.assertEqual(meta["id"], self.ref)
        self.assertTrue(meta["is_private"] and meta["enable_internet"])
        self.assertFalse(meta["enable_gpu"] or meta["enable_tpu"] or meta["dataset_sources"])
        nb = nbformat.read(folder / meta["code_file"], 4)
        for cell in nb.cells[1:]:
            compile(cell.source, cell.id, "exec")
        body = "\n".join(c.source for c in nb.cells)
        self.assertIn(self.dataset, body)
        self.assertIn("public=False", body)
        self.assertNotIn("torch.cuda.get_device_name", body)
        self.sources.append({"ref": self.dataset, "private": False})
        self.assertEqual(moss_pack.build()["state"], "CONFLICT")
        self.sources[0]["private"] = True
        self.api.dataset_status.return_value = "ready"
        self.files.extend([{"path": "env-manifest.json"}, {"path": f"core-{self.rev[:12]}.pack"}])
        self.assertEqual(moss_pack.build()["state"], "CONFLICT")
        self.files.append({"path": f"torch-{self.rev[:12]}.pack"})
        self.assertTrue(moss_pack.build()["ready"])
        self.api.kernels_push.assert_called_once()

    def test_attach_avoids_ambiguous_mount_and_installer(self):
        nb = nbformat.v4.new_notebook(cells=[
            nbformat.v4.new_code_cell(moss_pack.INSTALL.read_text(encoding="utf8"), id="provision")])
        nb.cells[0].source += "\nprepare_jit_cache(ENV)\n"
        with self.assertRaisesRegex(ValueError, "冲突"):
            moss_pack.attach(nb, dict(dataset_sources=[self.dataset.replace("me/", "other/")]))
        meta = dict(dataset_sources=["me/photos"])
        moss_pack.attach(nb, meta)
        self.assertEqual(meta["dataset_sources"], ["me/photos", self.dataset])
        source = nb.cells[0].source
        compile(source, "provision", "exec")
        self.assertNotIn("urlopen", source)
        self.assertNotIn('"pip", "install"', source)
        self.assertIn("torch.cuda.get_device_capability", source)
        self.assertIn("prepare_jit_cache(ENV)\n", source)

    def test_offline_smoke_builds_or_reuses_private_kernels(self):
        from tools.moss_smoke import build

        ref = "me/moss-smoke"
        weights = "me/moss-image-base-bf16-te-int8"
        kernels = f"me/moss-t4-kernels-{self.rev[:12]}"
        self.sources.append({"ref": kernels, "private": False})
        self.api.dataset_status.return_value = "ready"
        self.files.extend([{"path": "t4-manifest.json"}, {"path": "t4-kernels.pack"}])
        with patch.object(moss_pack, "status", return_value={"ready": True}):
            nb, meta = build(ref, precompile=True)
            self.assertEqual(set(meta["dataset_sources"]), {weights, self.dataset})
            self.assertTrue(meta["is_private"] and meta["enable_gpu"])
            self.assertFalse(meta["enable_internet"])
            self.assertEqual([c.id for c in nb.cells[-2:]], ["precompile", "train"])
            self.assertNotIn("hf_hub_download", "\n".join(c.source for c in nb.cells))
            self.sources[0]["private"] = True
            nb, meta = build(ref)
            self.assertEqual(set(meta["dataset_sources"]), {weights, self.dataset, kernels})
            self.assertNotIn("precompile", [c.id for c in nb.cells])
            with self.assertRaisesRegex(ValueError, "已有 T4"):
                build(ref, precompile=True)
        self.api.kernels_push.assert_not_called()

    def test_restore_kernels_only_for_matching_runtime_and_digest(self):
        code = (moss_pack.ENVIRONMENT / "moss_kernels.py").read_text(encoding="utf8")
        namespace = dict(BASE=self.root, ENV={}, json=json, hashlib=hashlib, signature="current", KERNEL_REF=None)
        exec(code, namespace)
        restore = namespace["restore_moss_kernels"]
        archive = self.root / "t4-kernels.pack"
        with tarfile.open(archive, "w:gz") as pack:
            info = tarfile.TarInfo("triton/kernel.bin")
            info.size = 3
            pack.addfile(info, io.BytesIO(b"abc"))
        manifest = self.root / "t4-manifest.json"
        details = dict(runtime="other", arch="sm75", files=1, sha256=hashlib.sha256(archive.read_bytes()).hexdigest())
        manifest.write_text(json.dumps(details))
        restore(self.root)
        target = Path(namespace["ENV"]["TRITON_CACHE_DIR"]) / "kernel.bin"
        self.assertFalse(target.exists())
        manifest.write_text(json.dumps(dict(details, runtime="current")))
        restore(self.root)
        self.assertEqual(target.read_bytes(), b"abc")
        archive.write_bytes(b"bad")
        with self.assertRaisesRegex(RuntimeError, "校验失败"):
            restore(self.root)

    def test_restore_rejects_corruption_and_preserves_binary_files(self):
        source = self.root / "datasets" / self.dataset
        source.mkdir(parents=True)
        files = []
        native_lib = "venv/lib/site-packages/torch/lib/libtorch.so"
        for part, members in {
            "core": ["python/bin/python", "venv/bin/kogine", "trainer/scripts/train/moss.py"],
            "torch": [native_lib]}.items():
            path = source / f"{part}-{self.rev[:12]}.pack"
            with tarfile.open(path, "w:gz") as archive:
                for name in members:
                    info = tarfile.TarInfo(name)
                    info.size, info.mode = 3, 0o755
                    archive.addfile(info, io.BytesIO(b"\0\xff\0"))
            files.append(dict(name=path.name, size=path.stat().st_size,
                              sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
        manifest = source / "env-manifest.json"
        manifest.write_text(json.dumps(dict(revision=self.rev, files=files, python="3.12")))
        restore = (moss_pack.ENVIRONMENT / "moss_restore.py").read_text(encoding="utf8")

        def unpack(base):
            base.mkdir(exist_ok=True)
            exec(restore, dict(INPUT=self.root, REV=self.rev, BASE=base, REPO=base / "trainer",
                               venv=base / "venv", PYTHON=str(base / "python/bin/python"), Path=Path,
                               PACK_REF=self.dataset, os=os, hashlib=hashlib, re=re, subprocess=subprocess,
                               json=json, ENV={}))

        target = self.root / "good"
        unpack(target)
        self.assertEqual((target / native_lib).read_bytes(), b"\0\xff\0")
        path.write_bytes(b"X" * path.stat().st_size)
        with self.assertRaisesRegex(RuntimeError, "校验失败"):
            unpack(self.root / "bad")
        self.assertFalse((self.root / "bad/dataset-installed").exists())
