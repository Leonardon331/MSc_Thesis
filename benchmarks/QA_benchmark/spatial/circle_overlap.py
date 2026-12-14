"""Overlapping and non-overlapping circles

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Consider only objects with centroids in the bottom-left quadrant. Model objects as circles
based on their areas. How many objects overlap at least one other circle in this scope?

Answer calculation:
1. Select the objects in the requested region and calculate circle radii.
2. Compare pairwise centroid distances with the sum of radii, excluding self-pairs.
3. Identify objects overlapping at least one circle or none (tangency is excluded).
4. Apply the class filter to the flags and count matching objects.
"""

import numpy as np
from scipy.spatial.distance import cdist

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    overlap = rng.choice([True, False])

    # Choose a region and a biological class.
    quadrant = rng.choice([None, 1, 2, 3, 4])
    right = data.centroid_x >= WIDTH / 2
    bottom = data.centroid_y >= HEIGHT / 2

    if quadrant == 1:
        region_objects = data[right & ~bottom]
    elif quadrant == 2:
        region_objects = data[~right & ~bottom]
    elif quadrant == 3:
        region_objects = data[~right & bottom]
    elif quadrant == 4:
        region_objects = data[right & bottom]
    else:
        region_objects = data

    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])

    if quadrant is None:
        region_text = "the whole image"
    else:
        region_text = f"the {QUADRANT_NAMES[quadrant - 1]} quadrant"

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    if overlap:
        overlap_description = "overlap at least one other circle"
    else:
        overlap_description = "overlap no other circle"

    question = (
        f"Consider only objects with centroids in {region_text}. Model objects as "
        f"circles based on their areas. How many "
        f"{selected_class_text}objects {overlap_description} in this scope?"
    )

    if quadrant is not None:
        question = (
            f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
            + question
        )

    # Answer generation
    # Two equivalent-area circles overlap if their center distance is less than the sum of radii.
    points = region_objects[CENTROID_COLUMNS].to_numpy()
    radii = np.sqrt(region_objects.area.to_numpy() / np.pi)
    overlaps = cdist(points, points) < radii[:, None] + radii[None, :]
    np.fill_diagonal(overlaps, False)
    overlap_flags = overlaps.any(axis=1)

    if not overlap:
        overlap_flags = ~overlap_flags

    if selected_class is not None:
        overlap_flags = overlap_flags[region_objects.object_class.eq(selected_class).to_numpy()]

    answer = int(overlap_flags.sum())

    # Analytical metadata
    columns_used = []
    columns_used.append("area")
    columns_used.extend(CENTROID_COLUMNS)

    if selected_class is not None:
        columns_used.append("object_class")

    methods = []

    if quadrant:
        methods.append("filter")

    methods.extend(["equivalent_circle", "circle_overlap"])

    if selected_class is not None:
        methods.append("filter")

    methods.append("count")

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_class": selected_class,
            "quadrant": quadrant,
            "overlap": overlap,
        },
    }
