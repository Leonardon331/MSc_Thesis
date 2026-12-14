"""Percentage of a mask in a quadrant

Example question:
What percentage of the pixels of mask 1029 lie in the bottom-left quadrant?

Answer calculation:
1. Count the selected mask's pixels within the requested quadrant.
2. Divide by the total pixels of that mask and multiply by 100.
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

    object_id = int(data.iloc[rng.randrange(len(data))].object_id)
    quadrant = rng.randint(1, 4)

    # Question generation
    question = (
        f"What percentage of the pixels of mask {object_id} lie in the {QUADRANT_NAMES[quadrant - 1]} quadrant?"
    )

    # Answer generation
    # Count the selected mask's pixels inside the quadrant and in the whole image.
    x0, y0, x1, y1 = QUADRANTS[quadrant]
    quadrant_pixel_count = np.count_nonzero(labels[y0:y1, x0:x1] == object_id)
    mask_pixel_count = np.count_nonzero(labels == object_id)

    answer = 100 * quadrant_pixel_count / mask_pixel_count

    # Return the Q&A record
    return {
        "text": question,
        "answer": answer,
        "columns": [],
        "operations": [
            "select_mask",
            "select_region",
            "count",
            "count",
            "percentage",
        ],
        "parameters": {"object_id": object_id, "quadrant": quadrant},
    }
