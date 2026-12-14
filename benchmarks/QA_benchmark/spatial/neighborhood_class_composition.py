"""Local class composition

Example question:
Among all other objects whose centroids are within 205.28 pixels of the centroid of object 86,
what percentage belong to insulin?

Answer calculation:
1. Exclude the anchor and select objects within the stated centroid radius.
2. Count objects by class.
3. Return the most frequent class or the specified class percentage.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    object_classes = sorted(data.object_class.unique())

    # Parameter sampling
    question_variant = rng.choice(["percentage", "most_frequent_class"])

    anchor_object = data.iloc[rng.randrange(len(data))]
    other_objects = data[data.object_id != anchor_object.object_id]
    distances = np.linalg.norm(
        (
            other_objects[CENTROID_COLUMNS].to_numpy()
            - anchor_object[CENTROID_COLUMNS].to_numpy(dtype=float)
        ),
        axis=1,
    )

    # Sample a radius from nearby object distances.
    nearby_distances = np.sort(distances)[:20]

    radius = round(float(rng.choice(nearby_distances)), 2)

    neighbor_objects = other_objects[distances <= radius]

    if neighbor_objects.empty:
        return None  # Empty neighborhood.

    methods = ["select", "filter", "euclidean_distance", "filter"]
    columns_used = ["object_id", "object_class"] + CENTROID_COLUMNS

    if question_variant == "most_frequent_class":
        counts = neighbor_objects.object_class.value_counts().sort_index()

        # Question generation
        question = (
            f"Which object class is most frequent among other objects whose centroids lie within "
            f"{radius} pixels of the centroid of object {anchor_object.object_id}?"
        )

        question += " Break ties alphabetically."

        # Answer generation
        answer = counts.idxmax()

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": columns_used,
            "operations": methods + ["group", "count", "argmax"],
            "parameters": {
                "object_id": int(anchor_object.object_id),
                "radius": radius,
                "target": "most_frequent_class",
            },
        }

    selected_class = rng.choice(object_classes)

    # Question generation
    question = (
        f"Among all other objects whose centroids are within {radius} pixels of the centroid of object "
        f"{anchor_object.object_id}, what percentage belong to {selected_class}?"
    )

    # Answer generation
    answer = 100*neighbor_objects.object_class.eq(selected_class).mean()

    # Return the Q&A record
    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods + ["comparison", "percentage"],
        "parameters": {
            "object_id": int(anchor_object.object_id),
            "object_class": selected_class,
            "radius": radius,
            "target": "percentage",
        },
    }
