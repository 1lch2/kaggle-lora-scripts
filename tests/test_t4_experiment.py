import csv
from io import StringIO
from unittest import TestCase

import jobs
from experiments.t4.build import one_epoch
from experiments.t4.report import read_steps, report


class T4ExperimentTests(TestCase):
    def test_preserve_group_repeats_and_optimizer_without_reusing_save_schedule(self):
        groups = [dict(name="1_low", count=2, repeats=1), dict(name="3_high", count=1, repeats=3)]
        config = jobs.normalize(jobs.defaults() | dict(
            data_ref="me/images", train_data_dir="group", data_groups=groups, use_pack=True,
            model_ref="me/weights", pretrained_model_name_or_path="model.safetensors",
            vae="vae.safetensors", qwen3_ref="me/weights", qwen3="qwen.safetensors",
            output_name="test", optimizer_type="Prodigy", network_dim=16, network_alpha=8,
            train_batch_size=1, num_gpus=2, max_train_epochs=12, learning_rate=1.0,
            advanced={"gradient_checkpointing": True, "save_every_n_epochs": 2, "unet_lr": "1"}))
        source = dict(STUDIO_CONFIG=config, PLAN=jobs._plan(config), INPUTS=jobs._inputs(config))
        experiment = one_epoch(source)
        self.assertFalse(experiment["checkpoint_sync"])
        self.assertEqual(config["max_train_epochs"], 12)
        self.assertEqual(config["advanced"]["save_every_n_epochs"], 2)
        plan = jobs._plan(config)
        plan["settings"].pop("save_every_n_epochs")
        plan["settings"]["max_train_epochs"] = 1
        self.assertEqual(jobs._plan(experiment), plan)
        self.assertEqual(jobs.preview(experiment)["dataset_toml"], jobs.preview(config)["dataset_toml"])
        source["PLAN"]["groups"] = []
        with self.assertRaises(ValueError):
            one_epoch(source)

    def test_spliced_log_does_not_hide_missing_steps(self):
        raw = ('progress T4_STEP {"step":1,"seconds":5,"loss":0.01} LORA_GPU {}\n'
               'T4_STEP {"step":1,"seconds":5,"loss":0.01}\n'
               'T4_STEP {"step":3,"seconds":4,"loss":0.02}')
        rows, bad = read_steps(raw)
        out = StringIO()
        self.assertEqual(report(rows, bad, 3, out), 1)
        self.assertEqual([r["step"] for r in csv.DictReader(StringIO(out.getvalue()))], ["1", "3"])
