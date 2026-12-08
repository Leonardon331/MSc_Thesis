from pathlib import Path
from shutil import copy2

import numpy as np
import tifffile
from skimage.measure import label
from skimage.morphology import disk, closing

# Input and output directories
root = Path("/Users/leo/Groningen/Groningen_Local_Project/Thesis/MSc_Thesis")

image_dir = root / "project_data" / "Ahmad Data" / "HAADFs"
mask_dir = root / "project_data" / "Ahmad Data" / "SAM Masks"
output_dir = root / "project_data" / "cleaned_data"

# Class order used by the authors
classes = [
    "Insulin",
    "Nucleic acids",
    "Exocrine granules",
    "PP or Ghrelin",
    "Glucagon",
]

image_files = sorted(image_dir.glob("Tile_*.tiff"))

if not image_files:
    raise FileNotFoundError("No tile images found.")

output_dir.mkdir(parents=True, exist_ok=True)

# Collect instance label images and object classes
labels = []
object_classes = []

for image_file in image_files:
    tile = image_file.stem
    image_shape = tifffile.imread(image_file).shape
    class_map = np.zeros(image_shape, dtype=np.uint8)

    for class_id, object_class in enumerate(classes, start=1):

        # 1. Select the first SAM mask per prediction
        with np.load(mask_dir / object_class / f"{tile}.npz") as data:
            selected = data["masks_1"]

        if selected.size == 0:
            continue

        # 2. Combine all masks of the same class
        combined = selected.any(axis=0)

        # 3. Apply the authors' nucleic acid postprocessing
        if object_class == "Nucleic acids":
            radius = 70 if tile == "Tile_16" else 20
            combined = closing(combined, disk(radius, dtype=bool), mode="ignore")

        # 4. Resolve cross-class overlaps using the authors' class order
        class_map[combined] = class_id

    # 5. Identify individual objects and assign globally unique IDs
    tile_labels = np.zeros(image_shape, dtype=np.uint32)

    for class_id, object_class in enumerate(classes, start=1):
        components = label(class_map == class_id)
        foreground = components > 0
        n_objects = int(components.max())

        tile_labels[foreground] = (
            components[foreground] + len(object_classes)
        )

        object_classes.extend(
            [object_class.lower().replace(" ", "_")] * n_objects
        )

    labels.append(tile_labels)

    # Copy the original EM image
    copy2(image_file, output_dir / image_file.name)

    print(f"{tile}: {len(np.unique(tile_labels[ tile_labels > 0 ]))} objects")

# Save the complete segmentation dataset
np.savez_compressed(
    output_dir / "masks.npz",
    labels=np.stack(labels),
    object_classes=np.asarray(object_classes, dtype=str),
    image_files=np.asarray([file.name for file in image_files], dtype=str),
)

print(f"Saved {len(object_classes)} objects across {len(image_files)} tiles")