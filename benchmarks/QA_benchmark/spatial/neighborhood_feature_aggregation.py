"""Local feature aggregation

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the median mean intensity of exocrine_granules objects within a radius of 80 pixels
around object 658? Use centroid distances and exclude object 658 itself.

Answer calculation:
1. Select eligible objects other than the anchor.
2. Calculate centroid distances to the anchor and retain objects within the radius.
3. Calculate the requested total, mean or median feature value.
"""

import numpy as np
import pandas as pd

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

STAT_OPERATIONS = {
    "total": "sum",
    "average": "mean",
    "median": "median",
}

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


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    method = rng.choice(["total", "average", "median"])

    if method == "total":
        feature = "area"
    else:
        feature = rng.choice(FEATURES)

    anchor_object = data.iloc[rng.randrange(len(data))]

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    other_objects = selected_objects[selected_objects.object_id != anchor_object.object_id]
    distances = np.linalg.norm(
        (
            other_objects[CENTROID_COLUMNS].to_numpy()
            - anchor_object[CENTROID_COLUMNS].to_numpy(dtype=float)
        ),
        axis=1,
    )

    # Sample a radius from nearby object distances.
    nearby_distances = np.sort(distances)[:20]

    radius = max(10, round(float(rng.choice(nearby_distances)) / 10) * 10)

    neighbor_objects = other_objects[distances <= radius]

    # Question generation
    question = (
        f"What is the {method} {feature} of {selected_class or 'all'} objects within "
        f"a radius of {radius} pixels around object {anchor_object.object_id}? "
        f"Use centroid distances and exclude object {anchor_object.object_id} itself."
    )

    # Answer generation
    values = pd.Series(neighbor_objects[feature], dtype=float)

    if method == "total":
        answer = values.sum()
    elif method == "average":
        answer = values.mean()
    else:  # m == 'median'

        answer = values.median()

    # Analytical metadata
    columns_used = []
    columns_used.append("object_id")
    columns_used.extend(CENTROID_COLUMNS)

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.append(feature)
    methods = []
    methods.append("select")

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["filter", "euclidean_distance", "filter", STAT_OPERATIONS[method]])

    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_id": int(anchor_object.object_id),
            "object_class": selected_class,
            "radius": radius,
            "feature": feature,
            "aggregation": method,
        },
    }
