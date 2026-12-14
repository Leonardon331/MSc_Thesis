"""Masks intersecting or contained in a quadrant

Example question:
How many glucagon object masks intersect the top-left quadrant?

Answer calculation:
1. Count pixels of each mask in the specified quadrant.
2. For intersection, retain positive counts; for containment, require the full mask area.
3. Exclude background, apply any class filter and count or list the IDs.
"""

import numpy as np
import math

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    # Parameter sampling
    HEIGHT, WIDTH = labels.shape
    QUADRANTS = {1: (math.ceil(WIDTH / 2), 0, WIDTH, math.ceil(HEIGHT / 2)),
                 2: (0, 0, math.ceil(WIDTH / 2), math.ceil(HEIGHT / 2)),
                 3: (0, math.ceil(HEIGHT / 2), math.ceil(WIDTH / 2), HEIGHT),
                 4: (math.ceil(WIDTH / 2), math.ceil(HEIGHT / 2), WIDTH, HEIGHT)}

    mode = rng.choice(["intersect", "lie fully inside"])
    answer_format = rng.choice(["count", "list"])

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    quadrant = rng.randint(1, 4)

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    condition = (
        f"{selected_class_text}object masks {mode} the {QUADRANT_NAMES[quadrant - 1]} quadrant?"
    )

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    # Answer generation
    # Only the selected quadrant needs to be examined.
    x0, y0, x1, y1 = QUADRANTS[quadrant]
    region_labels = labels[y0:y1, x0:x1]
    counts = np.bincount(region_labels.ravel(), minlength=len(data) + 1)

    if mode == "lie fully inside":
        mask_pixel_counts = np.bincount(labels.ravel())
        present_ids = np.flatnonzero((counts > 0) & (counts == mask_pixel_counts))
        methods = ["select_region", "select_region", "set_difference"]
    else:
        present_ids = np.flatnonzero(counts > 0)
        methods = ["select_region", "unique"]

    present_ids = present_ids[present_ids > 0]

    if selected_class is not None:
        present_ids = present_ids[np.isin(present_ids, selected_objects.object_id)]

    # Obtain the matching object IDs.
    selected_ids = []

    for object_id in present_ids:
        selected_ids.append(int(object_id))

    if selected_class is None:
        columns_used = []
    else:
        columns_used = ["object_id", "object_class"]

    if selected_class is not None:
        methods.extend(["filter"])

    # Final answer and analytical metadata
    if answer_format == "list":
        answer = selected_ids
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
            "object_class": selected_class,
            "quadrant": quadrant,
            "position": mode,
        },
    }
