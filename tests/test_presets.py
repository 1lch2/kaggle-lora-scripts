from unittest import TestCase
import tomllib

import jobs
import presets
import training


class PresetChecks(TestCase):
    def test_moss_steps_and_group_repeats_survive_preset_edits(self):
        cfg = jobs.normalize(dict(engine="moss", model_ref="me/models", data_ref="me/photos",
            data_groups=[dict(name="1_low", count=2, repeats=1), dict(name="3_high", count=1, repeats=3)],
            **training.MOSS_FILES))
        text = presets.dumps(cfg)
        self.assertEqual(presets.loads(text), cfg)
        plan = jobs.preview(presets.loads(text.replace("max_train_steps = 20", "max_train_steps = 7")))
        self.assertFalse(plan["missing"])
        settings = tomllib.loads(plan["toml"])
        self.assertEqual(settings["max_train_steps"], 7)
        self.assertNotIn("max_train_epochs", settings)
        data = tomllib.loads(plan["dataset_toml"])["datasets"][0]
        self.assertEqual([s["num_repeats"] for s in data["subsets"]], [1, 3])
        # Without Studio's launch comment, a Qwen input must not select Anima.
        plain = presets.loads(text.split("# LoRA Studio:")[0])
        self.assertEqual(plain["engine"], "moss")

    def test_moss_base_weight_choices_preserve_fp16_compute_and_pack_selection(self):
        for name, use_pack in (("moss_image_base_bf16.safetensors", True),
                               ("moss_image_base_int8_convrot.safetensors", False)):
            with self.subTest(name=name):
                cfg = jobs.normalize(dict(engine="moss", model_ref="me/models", data_ref="me/photos",
                                          use_pack=use_pack, **training.MOSS_FILES))
                cfg["pretrained_model_name_or_path"] = f"diffusion_models/{name}"
                restored = presets.loads(presets.dumps(cfg))
                self.assertEqual(restored, cfg)
                settings = tomllib.loads(jobs.preview(restored)["toml"])
                self.assertEqual(settings["mixed_precision"], "fp16")
                self.assertEqual(settings["fp16_fix"], "online")
                self.assertNotIn("use_pack", settings)

    def test_moss_rejects_incompatible_weights_and_ignored_options(self):
        for changes in (dict(pretrained_model_name_or_path="moss_image_heal_int8_convrot.safetensors"),
                        dict(pretrained_model_name_or_path="moss_image_base_fp16_fixed.safetensors"),
                        dict(pretrained_model_name_or_path="backup_moss_image_base_bf16.safetensors"),
                        dict(qwen3="qwen3.5_9b_bf16.safetensors"),
                        dict(qwen3="qwen3.safetensors"), dict(vae="sdxl.safetensors"), dict(num_gpus=2),
                        dict(checkpoint_sync=True), dict(advanced={"enable_preview": True}),
                        dict(advanced={"max_train_steps": ""}), dict(advanced={"max_train_steps": 0})):
            with self.subTest(changes), self.assertRaises(ValueError):
                jobs.preview(dict(engine="moss", **changes))

    def test_moss_advanced_fields_round_trip_and_respect_caption_template(self):
        cfg = jobs.normalize(dict(engine="moss", resolution=832, lr_scheduler="cosine",
            advanced=dict(max_train_steps=100, gradient_accumulation_steps=4, lr_warmup_steps=5,
                          save_every_n_steps=25, keep_last=2, flip_aug=True, shuffle_caption=True,
                          caption_variants=2, caption_tag_dropout_rate=0.15)))
        text = presets.dumps(cfg)
        self.assertEqual(presets.loads(text), cfg)
        self.assertEqual(jobs._settings(presets.loads(text.split("# LoRA Studio:")[0])), jobs._settings(cfg))
        edited = presets.loads(text.replace('caption_template = "tags"', 'caption_template = "nl"'))
        active = jobs._settings(edited)
        self.assertEqual(active["caption_template"], "nl")
        self.assertFalse({"shuffle_caption", "caption_variants", "keep_tokens", "caption_tag_dropout_rate"} & active.keys())
        self.assertTrue(edited["advanced"]["shuffle_caption"])

    def test_moss_rejects_invalid_schedule_and_native_knobs(self):
        for changes in (dict(resolution=1088), dict(lr_scheduler="other"),
                        dict(advanced=dict(max_train_steps=10, lr_warmup_steps=10)),
                        dict(advanced=dict(gradient_accumulation_steps=1.5)),
                        dict(advanced=dict(max_grad_norm="")), dict(advanced=dict(keep_last=-1)),
                        dict(advanced=dict(caption_tag_dropout_rate=1.1)), dict(advanced=dict(caption_variants=0)),
                        dict(advanced=dict(timestep_sampling="other")), dict(advanced=dict(loss_type="masked_mse"))):
            with self.subTest(changes), self.assertRaises(ValueError):
                jobs.normalize(dict(engine="moss", **changes))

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
