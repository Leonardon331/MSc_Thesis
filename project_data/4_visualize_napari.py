"""Display stitched EM data with segmentation masks coloured by biological class."""

from pathlib import Path

import napari
import numpy as np
import tifffile
from matplotlib.colors import to_rgba
from napari.utils.colormaps import DirectLabelColormap


DATA = Path(__file__).resolve().parent / "stitched"

CLASS_COLORS = {
    "insulin": "tab:green",
    "glucagon": "tab:orange",
    "nucleic_acids": "tab:red",
    "exocrine_granules": "tab:blue",
    "pp_or_ghrelin": "tab:purple",
}

# Load the aligned EM image and instance labels.
image = tifffile.imread(DATA / "stitched_image.tiff")
with np.load(DATA / "stitched_masks.npz") as data:
    labels = data["labels"]
    object_classes = data["object_classes"]

# Object IDs start at 1; background (0) remains transparent.
# Map each original instance ID to its biological class colour.
colors = {0: (0, 0, 0, 0), None: (0, 0, 0, 0)}
colors.update({
    object_id: to_rgba(CLASS_COLORS[object_class])
    for object_id, object_class in enumerate(object_classes, start=1)
})

# Display the EM image and class-coloured instance masks.
viewer = napari.Viewer(title="Stitched pancreatic EM dataset")
viewer.add_image(image, name="EM image", colormap="gray")
mask_layer = viewer.add_labels(
    labels,
    name="Biological classes",
    colormap=DirectLabelColormap(color_dict=colors),
    opacity=0.4,
)
mask_layer.editable = False

# Run until the viewer is closed.
napari.run()
