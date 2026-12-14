"""Nearest centroid distance

Example question:
What is the Euclidean centroid distance from object ID 210 to its nearest other object among
all objects?

Answer calculation:
1. Select eligible objects other than the anchor.
2. Calculate their Euclidean centroid distances to the anchor.
3. Return the smallest distance.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    # Parameter sampling
    anchor_object = data.iloc[rng.randrange(len(data))]

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    other_objects = selected_objects[selected_objects.object_id != anchor_object.object_id]

    # Question generation
    question = (
        f"What is the Euclidean centroid distance from object ID {anchor_object.object_id} to its nearest "
        f"other object among {(selected_class or 'all')} objects?"
    )

    # Answer generation
    distances = np.linalg.norm(
        (
            other_objects[CENTROID_COLUMNS].to_numpy()
            - anchor_object[CENTROID_COLUMNS].to_numpy(dtype=float)
        ),
        axis=1,
    )

    answer = distances.min()

    # Analytical metadata
    columns_used = []
    columns_used.append("object_id")
    columns_used.extend(CENTROID_COLUMNS)

    if selected_class is not None:
        columns_used.append("object_class")

    methods = []
    methods.append("select")

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["filter", "euclidean_distance", "min"])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {"object_id": int(anchor_object.object_id), "object_class": selected_class},
    }
