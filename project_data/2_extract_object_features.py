from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops_table

# Configuration
data_dir = Path(
    "/Users/leo/Groningen/Groningen_Local_Project/"
    "Thesis/MSc_Thesis/project_data/stitched"
)

properties = [
    "label",
    "centroid",
    "area",
    "perimeter",
    "eccentricity",
    "solidity",
    "orientation",
    "intensity_mean",
    "intensity_median",
    "intensity_std",
    "intensity_min",
    "intensity_max",
]

# Load the spatially aligned EM image and global instance mask.
image = tifffile.imread(data_dir / "stitched_image.tiff")
with np.load(data_dir / "stitched_masks.npz") as data:
    labels = data["labels"]
    object_classes = data["object_classes"]

# Extract one row per nonzero object ID across the entire mosaic.
df = pd.DataFrame(
    regionprops_table(labels, intensity_image=image, properties=properties)
).rename(columns={
    "label": "object_id",
    "centroid-0": "centroid_y",
    "centroid-1": "centroid_x",
})

# Global object IDs start at 1; the corresponding class array starts at 0.
df["object_class"] = object_classes[df["object_id"].to_numpy(dtype=int) - 1]

# Minimum-area filtering has already been applied to the saved mask.
# Save a single feature table, preserving the original feature column order.
columns = ["object_id", "object_class", "centroid_x", "centroid_y", *properties[2:]]
df[columns].to_csv(data_dir / "object_features.csv", index=False)

print(f"Saved features for {len(df)} objects.")
