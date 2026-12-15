"""Circles intersected between farthest centroids

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Assume each object is a circle with its original area. How many pp_or_ghrelin circles does the line
segment between the two farthest-apart exocrine_granules object centroids intersect? Exclude
both endpoint objects. If distances tie, choose the pair with the lowest smaller ID, then the
lowest larger ID.

Answer calculation:
1. Find the farthest distinct centroid pair in the specified population.
2. Calculate radii of eligible circles, excluding the endpoints.
3. Find the shortest centroid distance to the finite segment.
4. Count circles with distance strictly smaller than their radius.
"""

import numpy as np
from scipy.spatial.distance import cdist

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    # Choose one class, or use all objects.
    target_class = rng.choice(sorted(data.object_class.unique()) + [None])
    target_objects = data

    if target_class is not None:
        target_objects = data[data.object_class == target_class]

    # Compute distances between distinct objects; ties use sorted object IDs.
    objects1 = selected_objects.sort_values("object_id")
    objects2 = objects1
    distances = cdist(objects1[CENTROID_COLUMNS], objects2[CENTROID_COLUMNS])
    valid = objects1.object_id.to_numpy()[:, None] != objects2.object_id.to_numpy()[None, :]

    distances[~valid] = -np.inf
    index = distances.argmax()
    row_index, column_index = np.unravel_index(index, distances.shape)
    object1 = objects1.iloc[row_index]
    object2 = objects2.iloc[column_index]

    # Question generation
    if target_class is not None:
        target_text = target_class + " "
    else:
        target_text = ""

    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    question = (
        "Assume each object is a circle with its original area. "
        f"How many {target_text}circles does the line segment between the two "
        f"farthest-apart {selected_class_text}object centroids intersect? "
        "Exclude both endpoint objects."
    )

    question += " If distances tie, choose the pair with the lowest smaller ID, then the lowest larger ID."

    # Answer generation
    # A segment must have two different centroid positions.
    if np.array_equal(object1[CENTROID_COLUMNS], object2[CENTROID_COLUMNS]):
        return None

    answer = len(circles_crossed(target_objects, object1, object2))

    # Analytical metadata
    columns_used = []
    columns_used.extend(["area", "object_id"])
    columns_used.extend(CENTROID_COLUMNS)

    if selected_class is not None:
        columns_used.append("object_class")

    if target_class is not None:
        columns_used.append("object_class")

    methods = []

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["euclidean_distance", "argmax"])

    if not target_class == selected_class:
        if target_class is not None:
            methods.append("filter")

    methods.extend(["equivalent_circle", "line_intersection", "count"])

    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {"object_class": selected_class, "target_object_class": target_class},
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
    distances_to_line = np.linalg.norm(
        points - (start + segment_fraction[:, None] * vector),
        axis=1,
    )

    return data[(distances_to_line < np.sqrt(data.area.to_numpy() / np.pi)) &
              ~data.object_id.isin([object1.object_id, object2.object_id])]
