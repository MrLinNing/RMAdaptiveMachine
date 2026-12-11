"""Class ordering and artifact locations for the Figure 5 experiments."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STYLES = ("Abstractionism", "Cartoon", "Dadaism", "Expressionism", "Impressionism", "Monet")
ANIMALS = ("Cats", "Dogs", "Rabbits")
CLASSES = [(style, animal) for style in STYLES for animal in ANIMALS]
SERIES = {
    "learn": ("noisy", "recovered"),
    "unlearn": ("full_finetune", "lora"),
    "continual_learn": ("full_finetune", "lora"),
}
VAE_ID = "stabilityai/sd-vae-ft-ema"
VAE_REVISION = "f04b2c4b98319346dad8c65879f680b1997b204a"
