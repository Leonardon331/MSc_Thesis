"""Local class composition

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Which object class is most common within a radius of 440 pixels around object 1113? Use
centroid distances and exclude object 1113 itself. Break ties alphabetically.

Answer calculation:
1. Exclude the anchor and select objects within the stated centroid radius.
2. Count objects by class.
3. Return the most frequent class or the specified class percentage.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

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

    radius = max(10, round(float(rng.choice(nearby_distances)) / 10) * 10)

    neighbor_objects = other_objects[distances <= radius]

    if neighbor_objects.empty:
        return None  # Empty neighborhood.

    methods = ["select", "filter", "euclidean_distance", "filter"]
    columns_used = ["object_id", "object_class"] + CENTROID_COLUMNS

    if question_variant == "most_frequent_class":
        counts = neighbor_objects.object_class.value_counts().sort_index()

        # Question generation
        question = (
            f"Which object class is most common within a radius of {radius} pixels around "
            f"object {anchor_object.object_id}? Use centroid distances and exclude "
            f"object {anchor_object.object_id} itself."
        )

        question += " Break ties alphabetically."

        # Answer generation
        answer = counts.idxmax()

        # Return the Q&A record
        return {
            "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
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
        f"What percentage of objects within a radius of {radius} pixels around "
        f"object {anchor_object.object_id} belong to {selected_class}? "
        f"Use centroid distances and exclude object {anchor_object.object_id} itself."
    )

    # Answer generation
    answer = 100*neighbor_objects.object_class.eq(selected_class).mean()

    # Return the Q&A record
    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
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
