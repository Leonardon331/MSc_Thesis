"""Masks intersected by a centroid line

Example question:
Which other object masks intersect the line segment connecting the centroids of objects 591 and
1015? Return object IDs in ascending order.

Answer calculation:
1. Round endpoint centroids to pixel coordinates, halves up.
2. Rasterize the line between them and read its mask labels.
3. Exclude background and both endpoint IDs, retaining unique IDs.
4. Count the IDs or return the list.
"""

import numpy as np
from skimage.draw import line

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    # Parameter sampling
    answer_format = rng.choice(["count", "list"])

    # Select two objects and order their IDs consistently.
    row_indices = rng.sample(range(len(data)), 2)
    pair = data.iloc[row_indices].sort_values("object_id")
    object1 = pair.iloc[0]
    object2 = pair.iloc[1]
    object_id1 = int(object1.object_id)
    object_id2 = int(object2.object_id)
    # Describe the selection.
    condition = (
        f"other object masks intersect the line segment connecting the centroids "
        f"of objects {object_id1} and {object_id2}?"
    )

    # Question generation
    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    # Answer generation
    x0, y0 = np.floor(object1[CENTROID_COLUMNS].to_numpy(float) + .5).astype(int)
    x1, y1 = np.floor(object2[CENTROID_COLUMNS].to_numpy(float) + .5).astype(int)
    line_rows, line_columns = line(y0, x0, y1, x1)
    intersected_ids = np.unique(labels[line_rows, line_columns])
    intersected_ids = intersected_ids[~np.isin(intersected_ids, [0, object_id1, object_id2])]

    # Obtain the matching object IDs.
    selected_ids = []

    for object_id in intersected_ids:
        selected_ids.append(int(object_id))

    columns_used = ["object_id"] + CENTROID_COLUMNS
    methods = [
        "select",
        "round",
        "rasterize_line",
        "unique",
        "filter",
    ]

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
            "object_id1": object_id1,
            "object_id2": object_id2,
        },
    }
