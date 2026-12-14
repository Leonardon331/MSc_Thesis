from pathlib import Path

import numpy as np
import pandas as pd
import tifffile
from skimage.measure import regionprops_table

# Input and output directory
root = Path("/Users/leo/Groningen/Groningen_Local_Project/Thesis/MSc_Thesis")
output_dir = root / "project_data" / "cleaned_data"

# Object properties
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

# Load the segmentation dataset
with np.load(output_dir / "masks.npz") as data:
    labels = data["labels"]
    object_classes = data["object_classes"]
    image_files = data["image_files"]

tables = []

# Extract object features for each tile
for label_image, image_file in zip(labels, image_files):
    image = tifffile.imread(output_dir / image_file)

    features = regionprops_table(
        label_image,
        intensity_image=image,
        properties=properties,
    )

    df = pd.DataFrame(features)

    df = df.rename(columns={
        "label": "object_id",
        "centroid-0": "centroid_y",
        "centroid-1": "centroid_x",
    })

    df["object_class"] = object_classes[
        df["object_id"].to_numpy(dtype=int) - 1
    ]
    df["image_file"] = image_file

    tables.append(df)

    print(f"{image_file}: extracted {len(df)} objects")

# Combine object features across all tiles
df = pd.concat(tables, ignore_index=True)

columns = [
    "object_id",
    "image_file",
    "object_class",
    "centroid_x",
    "centroid_y",
    *properties[2:],
]

df[columns].to_csv(output_dir / "object_features.csv", index=False)

print(f"Saved features for {len(df)} objects")