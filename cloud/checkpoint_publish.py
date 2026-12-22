"""Private, versioned LoRA weights. Runs in the Notebook kernel, not the trainer."""
import hashlib
import json
import shutil
import time
from pathlib import Path
from tempfile import TemporaryDirectory


def checkpoint_sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(8 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def checkpoint_dataset(api, ref):
    from kagglesdk.datasets.types.dataset_api_service import ApiGetDatasetRequest
    req = ApiGetDatasetRequest()
    req.owner_slug, req.dataset_slug = ref.split("/")
    with api.build_kaggle_client() as client:
        dataset = client.datasets.dataset_api_client.get_dataset(req)
    if not dataset.is_private or dataset.ref != ref:
        raise ValueError("中途权重 Dataset 非私有或账号不匹配")
    return dataset


def checkpoint_publisher(ref, output_name):
    if not ref:
        return None
    try:
        from kaggle import api
        owner, slug = ref.split("/")
        if api.get_config_value("username") != owner:
            raise ValueError("账号不匹配")
    except (Exception, SystemExit) as exc:
        print("中途权重同步不可用，请检查 Notebook 会话授权。", type(exc).__name__, flush=True)
        return None

    print("中途权重将同步至私有 Dataset", f"https://www.kaggle.com/datasets/{ref}", flush=True)
    metadata = dict(id=ref, title=slug.replace("-", " "), licenses=[dict(name="unknown")])
    published = 0
    dataset_id = None

    def publish(path):
        nonlocal published, dataset_id
        print("正在同步中途权重", path.name, flush=True)
        digest = checkpoint_sha256(path)
        with TemporaryDirectory(dir=path.parent) as tmp:
            folder = Path(tmp)
            # The CLI derives the local filename from a URL, including percent escapes.
            name = "lora" + path.name[len(output_name):]
            try:
                (folder / name).hardlink_to(path)
            except OSError:
                shutil.copyfile(path, folder / name)
            (folder / f"sha256-{digest}.txt").write_text(f"{digest}  {name}\n", encoding="utf8")
            (folder / "dataset-metadata.json").write_text(json.dumps(metadata), encoding="utf8")
            # Only append after creating our own private Dataset.
            if not published:
                result = api.dataset_create_new(tmp, public=False, quiet=True, convert_to_csv=False)
            else:
                for attempt in range(25):
                    if api.dataset_status(ref).lower() == "ready":
                        dataset = checkpoint_dataset(api, ref)
                        if dataset.current_version_number >= published:
                            break
                    if attempt == 24:
                        raise TimeoutError("上一版本仍在处理")
                    time.sleep(5)
                if (dataset.current_version_number != published or
                        (dataset_id is not None and dataset.id != dataset_id)):
                    raise RuntimeError("同步目标已变化")
                dataset_id = dataset.id
                (folder / "dataset-metadata.json").write_text(json.dumps(dict(metadata, id_no=dataset_id)),
                                                               encoding="utf8")
                result = api.dataset_create_version(tmp, version_notes=path.name, quiet=True,
                                                    delete_old_versions=False, convert_to_csv=False)
            if not result or result.error or result.status.lower() == "error":
                raise RuntimeError("Kaggle 拒绝同步")
            published += 1
            print("已提交中途权重", path.name, f"v{published}，等待 Kaggle 处理，请下载校验后再停训。", flush=True)

    return publish
