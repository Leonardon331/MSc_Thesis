"""Masks touching the image border

Example question:
How many object masks touch the top image border?

Answer calculation:
1. Read the labels on the requested image border(s).
2. Identify distinct nonzero mask IDs and apply any class filter.
3. Count the IDs or return the list.
"""

import numpy as np


def generate_question(data, rng, labels):
    # Parameter sampling
    edge = rng.choice(["top", "bottom", "left", "right"])
    answer_format = rng.choice(["count", "list"])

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

    condition = (
        f"{selected_class_text}object masks touch the {edge} image border?"
    )

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    # Answer generation
    border = {
        "top":labels[0,:],
        "bottom":labels[-1,:],
        "left":labels[:,0],
        "right":labels[:,-1],
    }[edge]
    present_ids = np.unique(border)
    present_ids = present_ids[present_ids != 0]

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

    methods = ["select_region", "unique"]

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
            "edge": edge,
        },
    }
