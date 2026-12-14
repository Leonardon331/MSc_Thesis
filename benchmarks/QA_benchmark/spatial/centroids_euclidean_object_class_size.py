"""Centroid distance between class-specific area extremes

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the Euclidean distance between the centroids of the largest exocrine_granules object and
the largest nucleic_acids object? Rank tied objects by ascending object ID.

Answer calculation:
1. Rank each specified class by area, breaking ties by ID.
2. Identify the two requested area extremes.
3. Calculate the Euclidean distance between their centroids.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    object_classes = sorted(data.object_class.unique())

    class1, class2 = sorted(rng.sample(object_classes, 2))
    direction1, direction2 = rng.choices(["smallest", "largest"], k=2)
    objects1 = data[data.object_class == class1]
    objects2 = data[data.object_class == class2]

    # Rank each population separately; the lowest ID breaks ties.
    object1 = objects1.sort_values(
        ["area", "object_id"],
        ascending=[direction1 == "smallest", True],
    ).iloc[0]
    object2 = objects2.sort_values(
        ["area", "object_id"],
        ascending=[direction2 == "smallest", True],
    ).iloc[0]
    methods = []

    if class1 is not None:
        methods.append("filter")

    methods.append("rank")

    if class2 is not None:
        methods.append("filter")

    methods.append("rank")

    # Question generation
    question = (
        f"What is the Euclidean distance between the centroids of the {direction1} "
        f"{class1} object and "
        f"the {direction2} {class2} object?"
    )

    question += " Rank tied objects by ascending object ID."

    # Answer generation
    answer = np.linalg.norm(
        object1[CENTROID_COLUMNS].to_numpy(float) - object2[CENTROID_COLUMNS].to_numpy(float),
    )

    # Return the Q&A record
    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": ["area", "object_id", "object_class"] + CENTROID_COLUMNS,
        "operations": methods + ["euclidean_distance"],
        "parameters": {
            "object_class1": class1,
            "object_class2": class2,
            "size1": direction1,
            "size2": direction2,
        },
    }
