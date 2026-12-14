"""Difference between quadrant feature aggregates

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the absolute difference between the total area of all objects with centroids in the
top-left quadrant and glucagon objects with centroids in the bottom-right quadrant?

Answer calculation:
1. Select objects in each specified class and centroid quadrant.
2. Calculate the requested total, mean or median feature value for each selection.
3. Take the absolute difference between the aggregates.
"""

import numpy as np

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
    method = rng.choice(["total", "average", "median"])

    if method == "total":
        feature = "area"
    else:
        feature = rng.choice(FEATURES)

    quadrant1, quadrant2 = rng.randint(1, 4), rng.randint(1, 4)

    # Assign centroids to quadrants. Centerlines belong to the right/bottom halves.
    right = data.centroid_x >= WIDTH / 2
    bottom = data.centroid_y >= HEIGHT / 2
    quadrants = np.full(len(data), 2)
    quadrants[right & ~bottom] = 1
    quadrants[~right & bottom] = 3
    quadrants[right & bottom] = 4
    region1 = data[quadrants == quadrant1]
    region2 = data[quadrants == quadrant2]

    class1 = rng.choice(sorted(data.object_class.unique()) + [None])
    objects1 = region1

    if class1 is not None:
        objects1 = region1[region1.object_class == class1]

    class2 = rng.choice(sorted(data.object_class.unique()) + [None])
    objects2 = region2

    if class2 is not None:
        objects2 = region2[region2.object_class == class2]

    if (class1, quadrant1) == (class2, quadrant2):
        return None  # Same scope.

    if (class1 or "all", quadrant1) > (class2 or "all", quadrant2):
        class1, class2 = class2, class1
        quadrant1, quadrant2 = quadrant2, quadrant1
        objects1, objects2 = objects2, objects1

    # Question generation
    question = (
        f"What is the absolute difference between the {method} {feature} of "
        f"{(class1 or 'all')} "
        f"objects with centroids in the {QUADRANT_NAMES[quadrant1 - 1]} quadrant and {(class2 or 'all')} objects with "
        f"centroids in the {QUADRANT_NAMES[quadrant2 - 1]} quadrant?"
    )

    question = (
        f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
        + question
    )

    # Answer generation
    # The sampled populations already contain only objects in the chosen regions.
    values1 = objects1[feature]
    values2 = objects2[feature]
    methods = ["quadrant_assignment", "filter", "filter"]

    if class1 is not None:
        methods.append("filter")

    if class2 is not None:
        methods.append("filter")

    if method == "total":
        aggregate1 = values1.sum()
        aggregate2 = values2.sum()
        methods.extend(["sum", "sum"])
    elif method == "average":
        aggregate1 = values1.mean()
        aggregate2 = values2.mean()
        methods.extend(["mean", "mean"])
    else:
        aggregate1 = values1.median()
        aggregate2 = values2.median()
        methods.extend(["median", "median"])

    answer = abs(aggregate1 - aggregate2)

    # Analytical metadata
    columns_used = []

    if class1 is not None:
        columns_used.append("object_class")

    if class2 is not None:
        columns_used.append("object_class")

    columns_used.extend(CENTROID_COLUMNS)
    columns_used.append(feature)

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods + ["subtract", "absolute_value"],
        "parameters": {
            "quadrant1": quadrant1,
            "quadrant2": quadrant2,
            "object_class1": class1,
            "object_class2": class2,
            "feature": feature,
            "aggregation": method,
        },
    }
