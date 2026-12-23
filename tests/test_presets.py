from unittest import TestCase
import tomllib

import jobs
import presets


class PresetChecks(TestCase):
    def test_legacy_output_recompiles_without_duplicate_prodigy_args(self):
        text = """
network_module = "networks.lora_anima"
pretrained_model_name_or_path = "/kaggle/input/datasets/me/w/anima.safetensors"
vae = "/kaggle/input/datasets/me/w/v.safetensors"
qwen3 = "/kaggle/input/datasets/me/q/text.safetensors"
dataset_config = "/kaggle/working/lora/run/dataset.toml"
logging_dir = "/kaggle/working/lora/run/logs"
output_dir = "/kaggle/working/lora/run"
attn_mode = "sdpa"
optimizer_type = "Prodigy"
optimizer_args = ["decouple=True", "weight_decay=0.01", "use_bias_correction=True", "d_coef=3.0"]
network_alpha = 8
max_train_epochs = 60
unet_lr = 1.0
text_encoder_lr = 1.0
save_every_n_epochs = 6
"""
        cfg = presets.loads(text)
        self.assertEqual(jobs.preview(cfg)["missing"], ["训练集"])
        self.assertEqual((cfg["model_ref"], cfg["qwen3_ref"]), ("me/w", "me/q"))
        self.assertEqual(cfg["advanced"]["prodigy_d_coef"], "3.0")
        rebuilt = tomllib.loads(jobs.preview(cfg)["toml"])
        for k, value in tomllib.loads(text).items():
            if k not in ("dataset_config", "logging_dir", "output_dir"):
                self.assertEqual(rebuilt[k], value, k)

    def test_flat_file_round_trip_and_external_edits(self):
        for engine in ("sdxl", "anima"):
            with self.subTest(engine):
                cfg = jobs.normalize(dict(engine=engine, height=1024, use_pack=True, num_gpus=1,
                    data_ref="me/images", train_data_dir="samples", dataset_repeats=3,
                    model_ref="me/models", pretrained_model_name_or_path="base.safetensors",
                    advanced=dict(save_every_n_epochs=2, cache_latents_to_disk=True)))
                text = presets.dumps(cfg)
                flat = tomllib.loads(text)
                self.assertFalse({"advanced", "model_ref", "dataset_config", "engine", "num_gpus"} & flat.keys())
                self.assertEqual(flat["resolution"], "768,1024")
                self.assertEqual(flat["train_data_dir"], "/kaggle/input/datasets/me/images/samples")
                self.assertEqual(presets.loads(text), cfg)
                edited = text.replace("network_dim = 16", "network_dim = 32").replace(
                    "save_every_n_epochs = 2", "save_every_n_epochs = 5")
                changed = presets.loads(edited)
                self.assertEqual((changed["network_dim"], changed["advanced"]["save_every_n_epochs"]), (32, 5))
                plain = presets.loads(text.split("# LoRA Studio:")[0])
                self.assertEqual(plain["engine"], engine)
                self.assertEqual(plain["height"], 1024)
                self.assertEqual(jobs._settings(plain), jobs._settings(cfg))

    def test_legacy_preset_still_loads(self):
        cfg = presets.loads("rank = 32\nepochs = 7\n[advanced]\nsave_every_n_epochs = 3")
        self.assertEqual((cfg["network_dim"], cfg["max_train_epochs"]), (32, 7))
        self.assertEqual(jobs._settings(cfg)["save_every_n_epochs"], 3)
