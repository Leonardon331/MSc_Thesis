"""Pairwise centroid distance statistics

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the median Euclidean distance between the centroids of all objects with centroids in
the top-left quadrant, counting each distinct pair once?

Answer calculation:
1. Select objects in the specified population and quadrant, if any.
2. Calculate Euclidean distances for all distinct unordered centroid pairs.
3. Apply the requested statistic, using sample variance or standard deviation when selected.
"""

import pandas as pd
from scipy.spatial.distance import pdist

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

STAT_OPERATIONS = {
    "minimum": "min",
    "maximum": "max",
    "average": "mean",
    "median": "median",
    "sample variance": "variance",
    "sample standard deviation": "standard_deviation",
}

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    method = rng.choice([
        "minimum",
        "maximum",
        "average",
        "median",
        "sample variance",
        "sample standard deviation",
    ])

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
        f"What is the {method} Euclidean distance between the centroids of "
        f"{selected_class or 'all'} objects{region_text}, counting each distinct pair once?"
    )

    if quadrant is not None:
        question = (
            f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
            + question
        )

    # Answer generation
    pair_distances = pd.Series(pdist(selected_objects[CENTROID_COLUMNS]), dtype=float)

    if method == "minimum":
        answer = pair_distances.min()
    elif method == "maximum":
        answer = pair_distances.max()
    elif method == "average":
        answer = pair_distances.mean()
    elif method == "median":
        answer = pair_distances.median()
    elif method == "sample variance":
        answer = pair_distances.var(ddof=1)
    else:  # method == 'sample standard deviation'

        answer = pair_distances.std(ddof=1)

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.extend(CENTROID_COLUMNS)
    methods = []

    if quadrant:
        methods.append("filter")

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["euclidean_distance", STAT_OPERATIONS[method]])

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
