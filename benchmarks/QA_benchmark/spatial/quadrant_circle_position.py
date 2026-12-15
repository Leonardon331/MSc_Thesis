"""Circle position relative to a quadrant

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Assume each object is a circle with its original area. How many pp_or_ghrelin circles lie partially
inside the top-left quadrant?

Answer calculation:
1. Calculate circle radii from areas for the selected population.
2. Compare circle extents and closest-point distances to the quadrant rectangle.
3. Apply the requested containment or intersection condition, excluding external tangency.
4. Count matching circles.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

QUADRANT_NAMES = ["top-right", "top-left", "bottom-left", "bottom-right"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    quadrant = rng.randint(1, 4)
    position = rng.choice(
        ["fully contained in", "partly intersecting but not fully contained in", "intersecting"],
    )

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

    if position == "fully contained in":
        position_text = "lie fully inside"
    elif position.startswith("partly"):
        position_text = "lie partially inside"
    else:
        position_text = "intersect"

    question = (
        "Assume each object is a circle with its original area. "
        f"How many {selected_class_text}circles {position_text} "
        f"the {QUADRANT_NAMES[quadrant - 1]} quadrant?"
    )

    question = (
        f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. "
        + question
    )

    # Answer generation
    # Circle tests use continuous bounds, not integer pixel slices.
    x0, y0, x1, y1 = {1:(WIDTH/2, 0, WIDTH, HEIGHT/2), 2:(0, 0, WIDTH/2, HEIGHT/2),
                      3:(0, HEIGHT/2, WIDTH/2, HEIGHT), 4:(WIDTH/2, HEIGHT/2, WIDTH, HEIGHT)}[quadrant]
    x = selected_objects.centroid_x.to_numpy()
    y = selected_objects.centroid_y.to_numpy()
    radii = np.sqrt(selected_objects.area.to_numpy() / np.pi)
    fully_inside = (x-radii >= x0) & (x+radii <= x1) & (y-radii >= y0) & (y+radii <= y1)
    intersects = (x-np.clip(x, x0, x1))**2 + (y-np.clip(y, y0, y1))**2 < radii**2

    if position == "fully contained in":
        matching_circles = fully_inside
    elif position.startswith("partly"):
        matching_circles = intersects & ~fully_inside
    else:
        matching_circles = intersects

    answer = int(matching_circles.sum())

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.append("object_class")

    columns_used.append("area")
    columns_used.extend(CENTROID_COLUMNS)
    methods = []

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["equivalent_circle", "circle_quadrant_relation", "count"])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_class": selected_class,
            "quadrant": quadrant,
            "position": position,
        },
    }
