"""Mask analysis in a rectangle

Example question:
How many insulin object masks intersect the rectangle 0 <= x < 1254, 3535 <= y < 4242?

Answer calculation:
1. Slice the label image using the stated half-open rectangle.
2. Select foreground pixels, optionally restricted to the requested class.
3. Count matching pixels or distinct mask IDs, as requested.
"""

import numpy as np


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    mode = rng.choice(["pixels", "objects"])

    # Choose two x and two y coordinates on a regular image grid.
    x_grid = np.unique(np.linspace(0, WIDTH, 9, dtype=int)).tolist()
    y_grid = np.unique(np.linspace(0, HEIGHT, 9, dtype=int)).tolist()
    x0, x1 = sorted(rng.sample(x_grid, 2))
    y0, y1 = sorted(rng.sample(y_grid, 2))
    rectangle = (x0, y0, x1, y1)
    rectangle_text = (
        f"the rectangle {x0} <= x < {x1}, {y0} <= y < {y1}"
    )
    region = labels[y0:y1, x0:x1]

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    if selected_class is None:
        matching_pixels = region > 0
    else:
        matching_pixels = np.isin(region, selected_objects.object_id)

    # Formulate and answer the sampled question.
    if mode == "pixels":
        # Question generation
        question = (
            f"How many pixels in {rectangle_text} belong to {selected_class or 'all'} "
            f"object masks?"
        )

        # Answer generation
        answer = int(matching_pixels.sum())
    else:
        # Question generation
        question = (
            f"How many {selected_class or 'all'} object masks intersect "
            f"{rectangle_text}?"
        )

        # Answer generation
        answer = len(np.unique(region[matching_pixels]))

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.extend(["object_id", "object_class"])

    methods = []
    methods.append("select_region")

    if selected_class is not None:
        methods.append("filter")

    methods.append("select_mask")

    if mode == "objects":
        methods.append("unique")

    methods.append("count")

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "rectangle": rectangle,
            "object_class": selected_class,
            "measure": mode,
        },
    }
