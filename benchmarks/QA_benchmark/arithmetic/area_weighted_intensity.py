"""Area-weighted mean intensity

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the area-weighted mean intensity of exocrine_granules objects with centroids in the
top-left quadrant?

Answer calculation:
1. Select objects in the specified class and quadrant, if any.
2. Multiply each mean intensity by its area and sum the products.
3. Divide by the total area of the selected objects.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    # Parameter sampling
    HEIGHT, WIDTH = labels.shape
    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    # Choose a spatial scope.
    quadrant = rng.choice([None, 1, 2, 3, 4])

    # Select centroids in the requested quadrant.
    right = selected_objects.centroid_x >= WIDTH / 2
    bottom = selected_objects.centroid_y >= HEIGHT / 2

    if quadrant == 1:
        region = selected_objects[right & ~bottom]
    elif quadrant == 2:
        region = selected_objects[~right & ~bottom]
    elif quadrant == 3:
        region = selected_objects[~right & bottom]
    elif quadrant == 4:
        region = selected_objects[right & bottom]
    else:
        region = selected_objects

    selected_objects = region

    if selected_objects.empty:
        return None  # A weighted mean requires at least one object.

    if quadrant is None:
        region_text = ""
    else:
        region_text = f" with centroids in the {QUADRANT_NAMES[quadrant - 1]} quadrant"

    # Question generation
    question = (
        f"What is the area-weighted mean intensity of {selected_class or 'all'} "
        f"objects{region_text}?"
    )

    if quadrant is not None:
        question = (
            f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
            + question
        )

    # Answer generation
    answer = np.average(selected_objects.intensity_mean, weights=selected_objects.area)

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.extend(["area", "intensity_mean"])

    if quadrant:
        columns_used.extend(CENTROID_COLUMNS)

    methods = []

    if selected_class is not None:
        methods.append("filter")

    if quadrant:
        methods.append("filter")

    methods.append("weighted_mean")

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {"object_class": selected_class, "quadrant": quadrant},
    }
