"""Masks spanning an image midline

Example question:
How many masks have occupied pixels on both sides of the vertical image midline?

Answer calculation:
1. Split the label image at the specified midline.
2. Identify nonzero mask IDs present on both sides.
3. Apply any class filter and count the remaining IDs.
"""

import numpy as np
import math


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    image_axis = rng.choice(["vertical", "horizontal"])

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    question = (
        f"How many {selected_class_text}masks have occupied pixels on both sides of the "
        f"{image_axis} image midline?"
    )

    # Answer generation
    # Split the label image at the chosen midline.
    if image_axis == "vertical":
        middle = math.ceil(WIDTH / 2)
        first_half = labels[:, :middle]
        second_half = labels[:, middle:]
    else:
        middle = math.ceil(HEIGHT / 2)
        first_half = labels[:middle, :]
        second_half = labels[middle:, :]

    # A spanning object has its ID present on both sides.
    first_counts = np.bincount(first_half.ravel(), minlength=len(data) + 1)
    second_counts = np.bincount(second_half.ravel(), minlength=len(data) + 1)
    present_ids = np.flatnonzero((first_counts > 0) & (second_counts > 0))
    present_ids = present_ids[present_ids > 0]

    if selected_class is not None:
        present_ids = present_ids[np.isin(present_ids, selected_objects.object_id)]

    answer = len(present_ids)

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.extend(["object_id", "object_class"])

    methods = []
    methods.extend(["select_region", "intersection"])

    if selected_class is not None:
        methods.append("filter")

    methods.append("count")

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {"object_class": selected_class, "axis": image_axis},
    }
