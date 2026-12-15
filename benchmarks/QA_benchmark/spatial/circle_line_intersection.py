"""Circles intersected by a centroid line

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Assume each object is a circle with its original area. How many insulin circles does the line segment
connecting the centroids of the smallest glucagon object and the smallest pp_or_ghrelin object
intersect? Exclude the endpoint objects. Rank tied objects by ascending object ID.

Answer calculation:
1. Identify the two area-ranked endpoint objects.
2. Calculate the radii of eligible other circles.
3. Find the shortest distance from each centroid to the finite line segment.
4. Count circles where this distance is strictly smaller than the radius.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    # Sample two class scopes and area directions.
    class1 = rng.choice(sorted(data.object_class.unique()) + [None])
    objects1 = data

    if class1 is not None:
        objects1 = data[data.object_class == class1]

    class2 = rng.choice(sorted(data.object_class.unique()) + [None])
    objects2 = data

    if class2 is not None:
        objects2 = data[data.object_class == class2]
    direction1, direction2 = rng.choices(["smallest", "largest"], k=2)

    # Keep symmetric endpoint descriptions in a consistent order.
    if ((class1 or "all"), direction1) > ((class2 or "all"), direction2):
        class1, class2 = class2, class1
        direction1, direction2 = direction2, direction1
        objects1, objects2 = objects2, objects1

    # Rank each population separately; the lowest ID breaks ties.
    object1 = objects1.sort_values(
        ["area", "object_id"],
        ascending=[direction1 == "smallest", True],
    ).iloc[0]
    object2 = objects2.sort_values(
        ["area", "object_id"],
        ascending=[direction2 == "smallest", True],
    ).iloc[0]
    ranking_methods = []

    if class1 is not None:
        ranking_methods.append("filter")

    ranking_methods.append("rank")

    if class2 is not None:
        ranking_methods.append("filter")

    ranking_methods.append("rank")

    if object1.object_id == object2.object_id:
        return None  # Endpoints must differ.

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    # A segment must have two different centroid positions.
    if np.array_equal(object1[CENTROID_COLUMNS], object2[CENTROID_COLUMNS]):
        return None

    # Question generation
    if class1 is not None:
        class1_text = class1 + " "
    else:
        class1_text = ""

    if class2 is not None:
        class2_text = class2 + " "
    else:
        class2_text = ""

    question = (
        "Assume each object is a circle with its original area. "
        f"How many {selected_class + ' ' if selected_class is not None else ''}circles does the "
        f"line segment connecting the centroids of the {direction1} {class1_text}object and the {direction2} "
        f"{class2_text}object intersect? Exclude the endpoint objects."
    )

    question += " Rank tied objects by ascending object ID."

    # Answer generation
    intersected_objects = circles_crossed(selected_objects, object1, object2)
    answer = len(intersected_objects)

    # Analytical metadata
    columns_used = []
    columns_used.extend(["area", "object_id"])
    columns_used.extend(CENTROID_COLUMNS)

    if selected_class is not None:
        columns_used.append("object_class")

    if class1 is not None:
        columns_used.append("object_class")

    if class2 is not None:
        columns_used.append("object_class")

    methods = []
    methods.extend(ranking_methods)

    if not (selected_class in (class1, class2) and "group" not in ranking_methods):
        if selected_class is not None:
            methods.append("filter")

    methods.extend(["equivalent_circle", "line_intersection", "count"])

    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_class": selected_class,
            "object_class1": class1,
            "object_class2": class2,
            "size1": direction1,
            "size2": direction2,
        },
    }


# Geometry calculation used by this subtype.

def circles_crossed(data, object1, object2):
    start = object1[CENTROID_COLUMNS].to_numpy(dtype=float)
    end = object2[CENTROID_COLUMNS].to_numpy(dtype=float)
    vector = end - start
    squared_length = np.dot(vector, vector)
    points = data[CENTROID_COLUMNS].to_numpy()

    # Project onto the finite segment, clamping the closest point to its endpoints.
    segment_fraction = np.clip((points - start) @ vector / squared_length, 0, 1)
    distances = np.linalg.norm(points - (start + segment_fraction[:, None] * vector), axis=1)

    return data[(distances < np.sqrt(data.area.to_numpy() / np.pi)) &
              ~data.object_id.isin([object1.object_id, object2.object_id])]
