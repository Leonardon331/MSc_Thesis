"""Feature extreme among overlapping or non-overlapping circles

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Consider only objects with centroids in the bottom-left quadrant, modeled as circles based on
their areas. What is the ID of the object with largest solidity among objects that overlap
another circle in this scope? Return 0 if no object qualifies. Break ties by the lowest object
ID.

Answer calculation:
1. Select objects in the region and calculate circle radii.
2. Identify circles overlapping another circle, excluding self-pairs and tangency.
3. Apply the requested overlap condition and class filter.
4. Rank by the feature and return the extreme ID, or zero if none qualify.
"""

import numpy as np
from scipy.spatial.distance import cdist

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

FEATURES = [
    "area",
    "perimeter",
    "eccentricity",
    "solidity",
    "intensity_mean",
    "intensity_median",
    "intensity_std",
    "intensity_min",
    "intensity_max",
]

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    overlap = rng.choice([True, False])
    direction = rng.choice(["smallest", "largest"])
    feature = rng.choice(FEATURES)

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
        overlap_description = "overlap another circle"
    else:
        overlap_description = "overlap no other circle"

    question = (
        f"Consider only objects with centroids in {region_text}, modeled as circles based on their areas. What is the ID of the "
        f"{selected_class_text}object with {direction} {feature} among objects that "
        f"{overlap_description} in this scope? Return 0 if no object "
        f"qualifies."
    )

    question += " Break ties by the lowest object ID."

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

    selected_objects = region_objects[overlap_flags]

    if selected_class is not None:
        selected_objects = selected_objects[selected_objects.object_class == selected_class]

    answer = 0

    if not selected_objects.empty:
        ranked = selected_objects.sort_values(
            [feature, "object_id"],
            ascending=[direction == "smallest", True],
        )
        answer = int(ranked.iloc[0].object_id)

    # Analytical metadata
    columns_used = []
    columns_used.extend(["object_id", "area"])
    columns_used.extend(CENTROID_COLUMNS)

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.append(feature)
    methods = []

    if quadrant:
        methods.append("filter")

    methods.extend(["equivalent_circle", "circle_overlap", "filter"])

    if selected_class is not None:
        methods.append("filter")

    methods.append("rank")

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_class": selected_class,
            "quadrant": quadrant,
            "overlap": overlap,
            "feature": feature,
            "extreme": direction,
        },
    }
