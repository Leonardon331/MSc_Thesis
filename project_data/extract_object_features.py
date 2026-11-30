from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops_table

# Root directory of the project
BASE_DIR = Path(__file__).resolve().parent
# Folder containing the TIFF image and NPZ files
folder = BASE_DIR / "Tile_08"

# Core properties: location, size, shape, and intensity
properties = [
    "centroid",
    "area", "perimeter", "eccentricity", "solidity", "orientation",
    "intensity_mean", "intensity_median", "intensity_std",
    "intensity_min", "intensity_max",
]

image = tifffile.imread(folder / f"{folder.name}_EM_Image.tiff")
rows = []

for file in sorted(folder.glob("*_masks.npz")):
    object_class = file.stem.removeprefix(f"{folder.name}_").removesuffix("_masks")

    with np.load(file) as data:
        best_indices = data["scores"].argmax(axis=1)

        for i, best in enumerate(best_indices):
            mask = data[f"masks_{best + 1}"][i]

            if not mask.any():
                continue

            features = regionprops_table(
                mask.astype(np.uint8),
                intensity_image=image,
                properties=properties,
            )

            row = {
                "object_id": len(rows) + 1,
                "object_class": object_class,
                "centroid_x": features["centroid-1"][0],
                "centroid_y": features["centroid-0"][0],
            }

            row.update({
                name: values[0]
                for name, values in features.items()
                if name not in ("centroid-0", "centroid-1")
            })

            rows.append(row)

df = pd.DataFrame(rows)
df.to_csv(folder / f"{folder.name}_object_features.csv", index=False)

print(f"Saved {len(df)} objects with {len(df.columns)} columns")