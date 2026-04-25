import fiftyone as fo
import fiftyone.zoo as foz
import os
from PIL import Image

# ===== CONFIG =====
OUTPUT_DIR = "./data/images"
MAX_SAMPLES = 3000   # keisk į 1000–10000
IMAGE_SIZE = (256, 256)

os.makedirs(OUTPUT_DIR, exist_ok=True)

print("Kraunamas OpenImages V6...")

# ===== CITY + NATURE FILTER =====
# OpenImages label mapping (supaprastintas)
classes = [
    "Tree",
    "Flower",
    "Building",
    "House",
    "Street",
    "City",
    "Landscape",
    "Mountain",
    "Sea",
    "River",
    "Forest"
]

dataset = foz.load_zoo_dataset(
    "open-images-v6",
    split="train",
    label_types=["classifications"],
    classes=classes,
    max_samples=MAX_SAMPLES,
)

print(f"Rasta: {len(dataset)} vaizdų")

count = 0

for sample in dataset:
    try:
        img = Image.open(sample.filepath).convert("RGB")
        img = img.resize(IMAGE_SIZE)

        out_path = os.path.join(OUTPUT_DIR, f"img_{count:06d}.jpg")
        img.save(out_path, quality=95)

        count += 1
    except:
        continue

print(f"Done. Išsaugota: {count} nuotraukų -> {OUTPUT_DIR}")