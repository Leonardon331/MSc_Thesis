"""Feature extreme among intersected circles

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Assume each object is a circle with its original area. Among the objects intersected by the line segment
connecting the centroids of the smallest nucleic_acids object and the largest pp_or_ghrelin
object, which has the largest solidity? Exclude both endpoint objects. Return its object ID, or
0 if none qualify. Rank tied objects by ascending object ID.

Answer calculation:
1. Identify the two area-ranked endpoint objects.
2. Find eligible circles intersecting their finite centroid segment, excluding endpoints and
   tangency.
3. Rank intersected objects by the requested feature, breaking ties by ID.
4. Return the selected ID, or zero if none qualify.
"""

import numpy as np

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

FEATURES = [
    "area",
    "perimeter",
    "eccentricity",
    "solidity",
    "intensity_mean",
    "intensity_median",
    "intensity_std",
    "intensity_min",
    "intensity_max",
]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    direction = rng.choice(["smallest", "largest"])
    feature = rng.choice(FEATURES)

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
    methods = []

    if class1 is not None:
        methods.append("filter")

    methods.append("rank")

    if class2 is not None:
        methods.append("filter")

    methods.append("rank")

    if object1.object_id == object2.object_id:
        return None  # Endpoints must differ.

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
        f"Among the objects intersected by the line segment connecting the centroids "
        f"of the {direction1} {class1_text}object and the {direction2} {class2_text}object, "
        f"which has the {direction} {feature}? Exclude both endpoint objects. "
        "Return its object ID, or 0 if none qualify."
    )

    question += " Rank tied objects by ascending object ID."

    # Answer generation
    selected_objects = circles_crossed(data, object1, object2)
    answer = 0

    if len(selected_objects):
        ranked_objects = selected_objects.sort_values(
            [feature, "object_id"],
            ascending=[direction == "smallest", True],
        )
        answer = int(ranked_objects.iloc[0].object_id)

    # Analytical metadata
    columns_used = []
    columns_used.extend(["area", "object_id"])
    columns_used.extend(CENTROID_COLUMNS)
    columns_used.append(feature)

    if class1 is not None:
        columns_used.append("object_class")

    if class2 is not None:
        columns_used.append("object_class")

    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods + ["equivalent_circle", "line_intersection", "rank"],
        "parameters": {
            "object_class1": class1,
            "object_class2": class2,
            "size1": direction1,
            "size2": direction2,
            "feature": feature,
            "extreme": direction,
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
    distances_to_line = np.linalg.norm(
        points - (start + segment_fraction[:, None] * vector),
        axis=1,
    )

    return data[(distances_to_line < np.sqrt(data.area.to_numpy() / np.pi)) &
              ~data.object_id.isin([object1.object_id, object2.object_id])]
