"""Neighbors within a circle edge distance

Example question:
Model objects as circles based on their areas. Overlapping circles have zero edge distance. How
many other objects are within a circle edge distance of 84.9 pixels from object 317?

Answer calculation:
1. Select eligible objects other than the anchor.
2. Calculate circle radii and centroid distances from the anchor.
3. Subtract both radii from each distance and clamp to zero.
4. Count or list objects within the stated edge distance.
"""

import numpy as np
import math

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    # Parameter sampling
    answer_format = rng.choice(["count", "list"])

    anchor_object = data.iloc[rng.randrange(len(data))]

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    other_objects = selected_objects[selected_objects.object_id != anchor_object.object_id]

    # Centroid distances minus the two radii give equivalent-circle edge distances.
    centroid_distances = np.linalg.norm(
        (
            other_objects[CENTROID_COLUMNS].to_numpy()
            - anchor_object[CENTROID_COLUMNS].to_numpy(dtype=float)
        ),
        axis=1,
    )
    edge_distances = np.maximum(
        0,
        (
            centroid_distances - np.sqrt(other_objects.area.to_numpy() / np.pi)
            - math.sqrt(anchor_object.area / math.pi)
        ),
    )

    # Sample a radius from nearby object distances.
    nearby_distances = np.sort(edge_distances)[:20]

    radius = round(float(rng.choice(nearby_distances)), 2)

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    condition = (
        f"other {selected_class_text}objects are within a circle edge distance of {radius} "
        f"pixels from object {anchor_object.object_id}?"
    )

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    question = (
        "Model objects as circles based on their areas. "
        "Overlapping circles have zero edge distance. "
        + question
    )

    # Answer generation
    selected_ids = other_objects.loc[edge_distances <= radius, "object_id"]

    # Obtain the matching object IDs.
    selected_ids = selected_ids.astype(int).tolist()
    columns_used = ["object_id", "area"] + CENTROID_COLUMNS

    if selected_class is not None:
        columns_used.extend(["object_class"])

    methods = ["select"]

    if selected_class is not None:
        methods.extend(["filter"])

    methods.extend([
        "filter",
        "equivalent_circle",
        "euclidean_distance",
        "subtract",
        "subtract",
        "max",
        "comparison",
    ])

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
        "text": question,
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
