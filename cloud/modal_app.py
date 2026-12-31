"""Private Studio functions. GPU resources are selected only by the local submit action."""
from pathlib import Path

import modal

from cloud.modal_spec import ANIMA_AUTO_TAG, APP, ENV, IMAGES, VOLUMES

app = modal.App(APP, include_source=False, tags={ANIMA_AUTO_TAG: "auto"})
models, inputs, outputs, checkpoints = (
    modal.Volume.from_name(name, environment_name=ENV) for name in VOLUMES
)


def _engine(name):
    image = modal.Image.from_name(IMAGES[name], environment_name=ENV)
    # Keep the container runtime separate from each trainer's pinned virtualenv.
    image = image.env({"PATH": "/usr/local/bin:/usr/local/nvidia/bin:/usr/bin:/bin"})
    if name == "moss":
        image = image.run_commands("/usr/local/bin/python -m pip install --no-cache-dir tensorboard==2.20.0")
    if modal.is_local():
        sources = {"modal_app.py", "modal_spec.py", "modal_runner.py", "modal_train.py", "data_layout.py",
                   "inspect_inputs.py", "config_files.py", "gpu_monitor.py", "prepare.py", "anima_runtime.py",
                   "tensorboard_monitor.py", "profile_step.py", "moss_config.py", "moss_train.py"}
        image = image.add_local_dir(Path(__file__).parent, "/root/cloud", ignore=lambda p: p.name not in sources)
    return app.function(image=image, min_containers=0, single_use_containers=True, retries=0,
                        volumes={"/models": models.with_mount_options(read_only=True),
                                 "/inputs": inputs, "/outputs": outputs, "/checkpoints": checkpoints})


@_engine("anima")
def train_anima(job_id=None, cfg=None, plan=None):
    from cloud.modal_runner import execute, preflight
    if job_id is None:
        return preflight("anima")
    execute("anima", job_id, cfg, plan, modal.current_function_call_id(), inputs, outputs, checkpoints)


@_engine("moss")
def train_moss(job_id=None, cfg=None, plan=None):
    from cloud.modal_runner import execute, preflight
    if job_id is None:
        return preflight("moss")
    execute("moss", job_id, cfg, plan, modal.current_function_call_id(), inputs, outputs, checkpoints)
