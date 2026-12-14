"""Centroid distance between area-ranked objects

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the Euclidean distance between the centroids of the largest object and the
fourth-smallest object? Rank tied objects by ascending object ID.

Answer calculation:
1. Rank all objects by area, breaking ties by ID.
2. Identify the objects at the two requested ranks.
3. Calculate the Euclidean distance between their centroids.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

RANK_PREFIX = {1: "", 2: "second-", 3: "third-", 4: "fourth-"}


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    rank1, rank2 = rng.choices(range(1, min(4, len(data)) + 1), k=2)
    direction1, direction2 = rng.choices(["smallest", "largest"], k=2)

    (rank1, direction1), (rank2, direction2) = sorted(
        [(rank1, direction1), (rank2, direction2)]
    )

    if direction1 == direction2:
        ranked_objects = data.sort_values(
            ["area", "object_id"],
            ascending=[direction1 == "smallest", True],
        )
        object1 = ranked_objects.iloc[rank1 - 1]
        object2 = ranked_objects.iloc[rank2 - 1]
        methods = ["rank"]
    else:
        object1 = data.sort_values(
            ["area", "object_id"],
            ascending=[direction1 == "smallest", True],
        ).iloc[rank1 - 1]
        object2 = data.sort_values(
            ["area", "object_id"],
            ascending=[direction2 == "smallest", True],
        ).iloc[rank2 - 1]
        methods = ["rank", "rank"]

    if object1.object_id == object2.object_id:
        return None  # Same endpoint.

    # Question generation
    question = (
        f"What is the Euclidean distance between the centroids of the "
        f"{RANK_PREFIX[rank1]}{direction1} object "
        f"and the {RANK_PREFIX[rank2]}{direction2} object?"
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
        "columns": ["area", "object_id"] + CENTROID_COLUMNS,
        "operations": methods + ["euclidean_distance"],
        "parameters": {
            "rank1": rank1,
            "rank2": rank2,
            "size1": direction1,
            "size2": direction2,
        },
    }
