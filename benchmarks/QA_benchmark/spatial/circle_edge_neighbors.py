"""Neighbors within a circle edge distance

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Assume each object is a circle with its original area. Overlapping circles have zero edge distance.
Which other pp_or_ghrelin objects are within 901 pixels of object 267, measured between
circle edges? Return object IDs in ascending order.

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

    sampled_distance = float(rng.choice(nearby_distances))
    radius = max(1, round(sampled_distance)) if sampled_distance > 0 else 0

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    condition = (
        f"other {selected_class_text}objects are within {radius} pixels of object {anchor_object.object_id}, "
        f"measured between circle edges?"
    )

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    question = (
        "Assume each object is a circle with its original area. "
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
