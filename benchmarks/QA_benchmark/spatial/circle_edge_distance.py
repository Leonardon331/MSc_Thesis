"""Circle edge distance

Example question:
Model objects as circles based on their areas. Overlapping circles have zero edge distance.
What is the circle edge distance between objects 138 and 187?

Answer calculation:
1. Calculate the radii of the two circles from their areas.
2. Calculate the Euclidean distance between their centroids.
3. Subtract both radii and clamp the result to zero.
"""

import numpy as np
import math

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    # Parameter sampling
    # Select two objects and order their IDs consistently.
    row_indices = rng.sample(range(len(data)), 2)
    pair = data.iloc[row_indices].sort_values("object_id")
    object1 = pair.iloc[0]
    object2 = pair.iloc[1]

    # Question generation
    question = (
        "Model objects as circles based on their areas. "
        "Overlapping circles have zero edge distance. "
        f"What is the circle edge distance between objects {object1.object_id} and "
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
        "text": question,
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
