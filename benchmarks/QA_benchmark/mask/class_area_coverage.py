"""Mask area coverage

Example question:
What percentage of pixels in the rectangle 0 <= x < 2508, 0 <= y < 2828, including background,
is covered by all object masks?

Answer calculation:
1. Select the image region and eligible masks.
2. Count eligible mask pixels within the region.
3. Divide by all region pixels, including background, and multiply by 100.
"""

import numpy as np
import math


def generate_question(data, rng, labels):
    # Parameter sampling
    HEIGHT, WIDTH = labels.shape
    QUADRANTS = {1: (math.ceil(WIDTH / 2), 0, WIDTH, math.ceil(HEIGHT / 2)),
                 2: (0, 0, math.ceil(WIDTH / 2), math.ceil(HEIGHT / 2)),
                 3: (0, math.ceil(HEIGHT / 2), math.ceil(WIDTH / 2), HEIGHT),
                 4: (math.ceil(WIDTH / 2), math.ceil(HEIGHT / 2), WIDTH, HEIGHT)}

    region_type = rng.choice([1, 2, 3, 4, "whole", "rectangle"])

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    if region_type == "whole":
        rectangle = (0, 0, WIDTH, HEIGHT)
    elif region_type == "rectangle":
        # Choose two x and two y coordinates on a regular image grid.
        x_grid = np.unique(np.linspace(0, WIDTH, 9, dtype=int)).tolist()
        y_grid = np.unique(np.linspace(0, HEIGHT, 9, dtype=int)).tolist()
        x0, x1 = sorted(rng.sample(x_grid, 2))
        y0, y1 = sorted(rng.sample(y_grid, 2))
        rectangle = (x0, y0, x1, y1)
    else:
        rectangle = QUADRANTS[region_type]

    x0, y0, x1, y1 = rectangle
    region_text = (
        f"the rectangle {x0} <= x < {x1}, {y0} <= y < {y1}"
    )

    # Question generation
    question = (
        f"What percentage of pixels in {region_text}, including background, "
        f"is covered by "
        f"{(selected_class or 'all')} object masks?"
    )

    # Answer generation
    x0, y0, x1, y1 = rectangle
    region = labels[y0:y1, x0:x1]

    if selected_class is None:
        occupied_pixels = region > 0
    else:
        occupied_pixels = np.isin(region, selected_objects.object_id)

    answer = 100*occupied_pixels.mean()

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.extend(["object_id", "object_class"])

    methods = []
    methods.append("select_region")

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["select_mask", "percentage"])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_class": selected_class,
            "quadrant": region_type,
            "rectangle": rectangle,
        },
    }
