"""Centroids in a quadrant

Example question:
The image is 5016 pixels wide and 5656 pixels high.
How many objects have centroids in the bottom-left quadrant?

Answer calculation:
1. Assign centroids to quadrants using the image midlines.
2. Select the specified quadrant and class, if any.
3. Count the objects or return their IDs.
"""

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    quadrant = rng.randint(1, 4)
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
        f"{selected_class_text}objects have centroids in the {QUADRANT_NAMES[quadrant - 1]} quadrant?"
    )

    if answer_format == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    question = (
        f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
        + question
    )

    # Answer generation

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

    selected_ids = region.object_id

    # Obtain the matching object IDs.
    selected_ids = selected_ids.astype(int).tolist()
    columns_used = CENTROID_COLUMNS.copy()
    methods = ["filter"]

    if selected_class is not None:
        columns_used.insert(0, "object_class")
        methods.insert(0, "filter")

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
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "result": answer_format,
            "object_class": selected_class,
            "quadrant": quadrant,
        },
    }
