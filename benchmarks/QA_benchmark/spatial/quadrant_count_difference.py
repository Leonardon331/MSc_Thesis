"""Difference between quadrant object counts

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the absolute difference between the number of all object centroids in the bottom-right
quadrant and the number of insulin object centroids in the top-left quadrant?

Answer calculation:
1. Assign centroids to quadrants.
2. Count objects independently in each specified class and quadrant.
3. Take the absolute difference between the counts.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    # Parameter sampling
    HEIGHT, WIDTH = labels.shape
    # Choose two classes (None means all objects) and two quadrants.
    classes = sorted(data.object_class.unique()) + [None]
    class1 = rng.choice(classes)
    class2 = rng.choice(classes)
    quadrant1, quadrant2 = rng.randint(1, 4), rng.randint(1, 4)

    if (class1, quadrant1) == (class2, quadrant2):
        return None  # Same scope.

    if (class1 or "all", quadrant1) > (class2 or "all", quadrant2):
        class1, class2 = class2, class1
        quadrant1, quadrant2 = quadrant2, quadrant1

    # Question generation
    question = (
        f"What is the absolute difference between the number of {(class1 or 'all')} "
        f"object centroids in the {QUADRANT_NAMES[quadrant1 - 1]} quadrant and the number of "
        f"{(class2 or 'all')} object centroids in the {QUADRANT_NAMES[quadrant2 - 1]} quadrant?"
    )

    question = (
        f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
        + question
    )

    # Answer generation
    # Assign centroids to quadrants. Centerlines belong to the right/bottom halves.
    right = data.centroid_x >= WIDTH / 2
    bottom = data.centroid_y >= HEIGHT / 2
    quadrants = np.full(len(data), 2)
    quadrants[right & ~bottom] = 1
    quadrants[~right & bottom] = 3
    quadrants[right & bottom] = 4

    # Select each region independently, then count its objects.
    objects1 = data[quadrants == quadrant1]
    objects2 = data[quadrants == quadrant2]
    methods = ["quadrant_assignment", "filter", "filter"]

    if class1 is not None:
        objects1 = objects1[objects1.object_class == class1]
        methods.append("filter")

    if class2 is not None:
        objects2 = objects2[objects2.object_class == class2]
        methods.append("filter")

    count1 = len(objects1)
    count2 = len(objects2)
    methods.extend(["count", "count"])

    answer = abs(count1 - count2)

    # Analytical metadata
    columns_used = []

    if class1 is not None:
        columns_used.append("object_class")

    if class2 is not None:
        columns_used.append("object_class")

    columns_used.extend(CENTROID_COLUMNS)

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods + ["subtract", "absolute_value"],
        "parameters": {
            "object_class1": class1,
            "object_class2": class2,
            "quadrant1": quadrant1,
            "quadrant2": quadrant2,
        },
    }
