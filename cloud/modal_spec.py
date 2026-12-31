"""Names shared by the local Studio and the deployed Modal app."""
import re

ENV = "main"
APP = "lora-studio"
ANIMA_AUTO_TAG = "anima_tail_blocks"
FUNCTIONS = {"anima": "train_anima", "moss": "train_moss"}
IMAGES = {"anima": "lora-kohya:26863d6df9e7", "moss": "lora-moss:78416a26f947"}
VOLUMES = ("lora-models", "lora-inputs", "lora-outputs", "lora-checkpoints")
JOB_ID = re.compile(r"lora-(anima|moss)-[0-9]{8}-[0-9]{6}-[a-f0-9]{12}")
