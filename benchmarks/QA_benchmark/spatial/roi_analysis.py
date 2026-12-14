"""Centroid analysis in a rectangle

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the density of pp_or_ghrelin object centroids per 10,000 square pixels of canvas area in
the rectangle 627 <= x < 2508, 2828 <= y < 3535, including background?

Answer calculation:
1. Select the specified population.
2. Filter centroids to the stated half-open rectangle.
3. Count or list objects, or divide the count by rectangle area and multiply by 10,000.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    question_variant = rng.choice(["count", "list", "density"])

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    if question_variant == "density" and rng.random() < 0.5:
        rectangle = (0, 0, WIDTH, HEIGHT)
    else:
        # Choose two x and two y coordinates on a regular image grid.
        x_grid = np.unique(np.linspace(0, WIDTH, 9, dtype=int)).tolist()
        y_grid = np.unique(np.linspace(0, HEIGHT, 9, dtype=int)).tolist()
        x0, x1 = sorted(rng.sample(x_grid, 2))
        y0, y1 = sorted(rng.sample(y_grid, 2))
        rectangle = (x0, y0, x1, y1)

    x0, y0, x1, y1 = rectangle
    rectangle_text = (
        f"the rectangle {x0} <= x < {x1}, {y0} <= y < {y1}"
    )
    selected = selected_objects[(
        selected_objects.centroid_x.ge(x0)
        & selected_objects.centroid_x.lt(x1)
    ) &
        selected_objects.centroid_y.ge(y0) & selected_objects.centroid_y.lt(y1)]

    if question_variant == "density":
        x0, y0, x1, y1 = rectangle

        # Question generation
        if selected_class is not None:
            selected_class_text = selected_class + " "
        else:
            selected_class_text = ""

        question = (
            f"What is the density of {selected_class_text}object centroids per 10,000 "
            f"square pixels of canvas area in {rectangle_text}, including background?"
        )

        # Answer generation
        answer = 10000 * len(selected) / ((x1-x0)*(y1-y0))

        # Analytical metadata
        density_columns = []

        if selected_class is not None:
            density_columns.append("object_class")

        density_columns.extend(CENTROID_COLUMNS)
        density_methods = []

        if selected_class is not None:
            density_methods.append("filter")

        density_methods.extend(["filter", "count", "divide", "multiply"])

        return {
            "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
            "answer": answer,
            "columns": density_columns,
            "operations": density_methods,
            "parameters": {
                "object_class": selected_class,
                "rectangle": rectangle,
                "result": question_variant,
            },
        }

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    condition = f"{selected_class_text}objects have centroids within {rectangle_text}?"

    if question_variant == "list":
        question = f"Which {condition} Return object IDs in ascending order."
    else:
        question = f"How many {condition}"

    # Answer generation
    selected_ids = selected.object_id

    # Obtain the matching object IDs.
    selected_ids = selected_ids.astype(int).tolist()
    columns_used = CENTROID_COLUMNS.copy()
    methods = ["filter"]

    if selected_class is not None:
        columns_used.insert(0, "object_class")
        methods.insert(0, "filter")

    # Final answer and analytical metadata
    if question_variant == "list":
        answer = sorted(selected_ids)
        columns_used.append("object_id")
        methods.append("lookup")
    else:
        answer = len(selected_ids)
        methods.append("count")

    # Return the Q&A record
    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "result": question_variant,
            "object_class": selected_class,
            "rectangle": rectangle,
        },
    }
