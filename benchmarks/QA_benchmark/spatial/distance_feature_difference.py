"""Feature difference for a closest or farthest cross-class pair

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the absolute difference in maximum intensity of the exocrine_granules and insulin
objects whose centroids are farthest by Euclidean distance? If tied, prefer the lowest
exocrine_granules ID, then the lowest insulin ID.

Answer calculation:
1. Calculate centroid distances between the two specified classes.
2. Select the closest or farthest pair, resolving ties by the ordered IDs.
3. Calculate the absolute feature difference or smallest axial angle.
"""

import numpy as np
from scipy.spatial.distance import cdist

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

FEATURES = [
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


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    object_classes = sorted(data.object_class.unique())

    # Parameter sampling
    direction = rng.choice(["closest", "farthest"])
    feature = rng.choice(FEATURES)

    class1, class2 = sorted(rng.sample(object_classes, 2))

    # Compute distances between distinct objects; ties use sorted object IDs.
    objects1 = data[data.object_class == class1].sort_values("object_id")
    objects2 = data[data.object_class == class2].sort_values("object_id")
    distances = cdist(objects1[CENTROID_COLUMNS], objects2[CENTROID_COLUMNS])
    if direction == "closest":
        index = distances.argmin()
    else:
        index = distances.argmax()

    row_index, column_index = np.unravel_index(index, distances.shape)
    object1 = objects1.iloc[row_index]
    object2 = objects2.iloc[column_index]

    # Question generation
    if feature == "orientation":
        metric = "smallest angle between the major axes (in radians)"
    else:
        metric = f"absolute difference in {feature}"

    question = (
        f"What is the {metric} of the {class1} and {class2} objects whose centroids "
        f"are {direction} by Euclidean distance? If tied, prefer the lowest {class1} ID, "
        f"then the lowest {class2} ID."
    )

    # Answer generation
    if feature == "orientation":
        # Major axes are undirected: angles repeat every pi radians.
        difference = abs(object1[feature] - object2[feature]) % np.pi
        answer = np.minimum(difference, np.pi - difference)
        difference_ops = ["axial_angle"]
    else:
        answer = abs(object1[feature] - object2[feature])
        difference_ops = ["subtract", "absolute_value"]

    # Analytical metadata
    methods = []

    if direction == "closest":
        direction_operation = "argmin"
    else:
        direction_operation = "argmax"

    methods.extend([
        "filter",
        "filter",
        "euclidean_distance",
        direction_operation,
        "lookup",
    ])
    methods.extend(difference_ops)

    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": ["object_class", "object_id"] + CENTROID_COLUMNS + [feature],
        "operations": methods,
        "parameters": {
            "object_class1": class1,
            "object_class2": class2,
            "distance_type": direction,
            "feature": feature,
        },
    }
