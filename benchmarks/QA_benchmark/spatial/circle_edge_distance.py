"""Circle edge distance

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Assume each object is a circle with its original area. Overlapping circles have zero edge distance. What
is the distance between the circle edges of objects 468 and 848?

Answer calculation:
1. Calculate the radii of the two circles from their areas.
2. Calculate the Euclidean distance between their centroids.
3. Subtract both radii and clamp the result to zero.
"""

import numpy as np
import math

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    # Select two objects and order their IDs consistently.
    row_indices = rng.sample(range(len(data)), 2)
    pair = data.iloc[row_indices].sort_values("object_id")
    object1 = pair.iloc[0]
    object2 = pair.iloc[1]

    # Question generation
    question = (
        "Assume each object is a circle with its original area. "
        "Overlapping circles have zero edge distance. "
        f"What is the distance between the circle edges of objects {object1.object_id} and "
        f"{object2.object_id}?"
    )

    # Answer generation
    # Centroid distance minus both equivalent-circle radii, clipped at zero.
    centroid_distance = np.linalg.norm(
        (
            object1[CENTROID_COLUMNS].to_numpy(dtype=float)
            - object2[CENTROID_COLUMNS].to_numpy(dtype=float)
        ),
    )
    radius1 = math.sqrt(object1.area / math.pi)
    radius2 = math.sqrt(object2.area / math.pi)

    answer = max(0.0, centroid_distance - radius1 - radius2)

    # Return the Q&A record
    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": ["object_id", "area"] + CENTROID_COLUMNS,
        "operations": [
            "select",
            "equivalent_circle",
            "euclidean_distance",
            "subtract",
            "subtract",
            "max",
        ],
        "parameters": {"object_id1": int(object1.object_id), "object_id2": int(object2.object_id)},
    }
