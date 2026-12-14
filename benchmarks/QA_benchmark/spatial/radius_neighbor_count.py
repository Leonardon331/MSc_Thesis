"""Neighbors within a centroid radius

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Which other exocrine_granules objects are within a radius of 2760 pixels around object 382?
Use centroid distances. Return object IDs in ascending order.

Answer calculation:
1. Select eligible objects other than the anchor.
2. Calculate Euclidean centroid distances from the anchor.
3. Count or list objects at or below the stated radius.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    answer_format = rng.choice(["count", "list"])

    anchor_object = data.iloc[rng.randrange(len(data))]

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    other_objects = selected_objects[selected_objects.object_id != anchor_object.object_id]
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

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    condition = (
        f"other {selected_class_text}objects are within a radius of {radius} pixels "
        f"around object {anchor_object.object_id}? Use centroid distances."
    )

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    # Answer generation
    selected_ids = other_objects.loc[distances <= radius, "object_id"]

    # Obtain the matching object IDs.
    selected_ids = selected_ids.astype(int).tolist()
    columns_used = ["object_id"] + CENTROID_COLUMNS

    if selected_class is not None:
        columns_used.extend(["object_class"])

    methods = ["select"]

    if selected_class is not None:
        methods.extend(["filter"])

    methods.extend(["filter", "euclidean_distance", "comparison"])

    # Final answer and analytical metadata
    if answer_format == "list":
        answer = sorted(selected_ids)
        columns_used.append("object_id")
        methods.append("lookup")
    else:
        answer = len(selected_ids)
        methods.append("count")

    # Return the Q&A record
    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "result": answer_format,
            "object_id": int(anchor_object.object_id),
            "object_class": selected_class,
            "radius": radius,
        },
    }
