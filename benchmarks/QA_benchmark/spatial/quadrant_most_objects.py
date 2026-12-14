"""Quadrant ranking by centroid count

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Rank the four image quadrants by the number of pp_or_ghrelin object centroids,
from fewest to most. Break ties alphabetically. Use the names "top-left",
"top-right", "bottom-left" and "bottom-right".

Answer calculation:
1. Select the specified population and assign centroids to quadrants.
2. Count objects in all four quadrants, including empty quadrants.
3. Rank all four quadrants by count, breaking ties alphabetically.
4. Return the quadrant names in ranked order.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    direction = rng.choice(["most", "fewest"])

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

    if direction == "most":
        order = "most to fewest"
    else:
        order = "fewest to most"

    question = (
        f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
        f"Rank the four image quadrants by the number of {selected_class_text}object "
        f"centroids, from {order}. Break ties alphabetically. "
        'Use the names "top-left", "top-right", "bottom-left" and "bottom-right".'
    )

    # Answer generation
    # Assign centroids to quadrants. Centerlines belong to the right/bottom halves.
    right = selected_objects.centroid_x >= WIDTH / 2
    bottom = selected_objects.centroid_y >= HEIGHT / 2
    quadrants = np.full(len(selected_objects), 2)
    quadrants[right & ~bottom] = 1
    quadrants[~right & bottom] = 3
    quadrants[right & bottom] = 4
    counts = np.bincount(quadrants, minlength=5)[1:]

    # Sort by count first and by quadrant name for ties.
    if direction == "most":
        ranked_quadrants = sorted(zip(-counts, QUADRANT_NAMES))
    else:
        ranked_quadrants = sorted(zip(counts, QUADRANT_NAMES))

    answer = []

    for _, quadrant_name in ranked_quadrants:
        answer.append(quadrant_name)

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.extend(CENTROID_COLUMNS)
    methods = []

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["quadrant_assignment", "group", "count", "rank", "lookup"])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {"object_class": selected_class, "direction": direction},
    }
