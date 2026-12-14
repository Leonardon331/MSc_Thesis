"""Pairwise circle edge distance statistics

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Model objects as circles based on their areas. Overlapping circles have zero edge distance.
What is the average circle edge distance between distinct pairs of all objects with centroids
in the top-left quadrant, counting each pair once?

Answer calculation:
1. Select the population and calculate circle radii from areas.
2. Calculate centroid distances for distinct unordered pairs.
3. Subtract the two radii from each distance and clamp to zero.
4. Calculate the requested statistic of the edge distances.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

STAT_OPERATIONS = {
    "minimum": "min",
    "maximum": "max",
    "average": "mean",
    "median": "median",
}

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    method = rng.choice(["minimum", "maximum", "average", "median"])

    quadrant = rng.choice([None, 1, 2, 3, 4])

    # Select centroids in the requested quadrant.
    right = data.centroid_x >= WIDTH / 2
    bottom = data.centroid_y >= HEIGHT / 2

    if quadrant == 1:
        region = data[right & ~bottom]
    elif quadrant == 2:
        region = data[~right & ~bottom]
    elif quadrant == 3:
        region = data[~right & bottom]
    elif quadrant == 4:
        region = data[right & bottom]
    else:
        region = data

    region_objects = region
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = region_objects

    if selected_class is not None:
        selected_objects = region_objects[region_objects.object_class == selected_class]

    if quadrant is None:
        region_text = ""
    else:
        region_text = f" with centroids in the {QUADRANT_NAMES[quadrant - 1]} quadrant"

    # Question generation
    question = (
        "Model objects as circles based on their areas. "
        "Overlapping circles have zero edge distance. "
        f"What is the {method} circle edge distance between distinct pairs of "
        f"{selected_class or 'all'} objects{region_text}, counting each pair once?"
    )

    if quadrant is not None:
        question = (
            f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
            + question
        )

    # Answer generation
    first_indices, second_indices = np.triu_indices(len(selected_objects), k=1)
    radii = np.sqrt(selected_objects.area.to_numpy() / np.pi)
    distances = np.maximum(
        0,
        pdist(selected_objects[CENTROID_COLUMNS]) - radii[first_indices] - radii[second_indices],
    )

    values = pd.Series(distances, dtype=float)

    if method == "minimum":
        answer = values.min()
    elif method == "maximum":
        answer = values.max()
    elif method == "average":
        answer = values.mean()
    else:  # method == 'median'
        answer = values.median()

    # Analytical metadata
    columns_used = []
    columns_used.append("area")
    columns_used.extend(CENTROID_COLUMNS)

    if selected_class is not None:
        columns_used.append("object_class")

    methods = []

    if quadrant:
        methods.append("filter")

    if selected_class is not None:
        methods.append("filter")

    methods.extend([
        "equivalent_circle",
        "euclidean_distance",
        "subtract",
        "subtract",
        "max",
        STAT_OPERATIONS[method],
    ])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_class": selected_class,
            "quadrant": quadrant,
            "statistic": method,
        },
    }
