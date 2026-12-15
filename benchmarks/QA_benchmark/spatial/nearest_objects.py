"""Nearest objects or their mean feature

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Which 5 other nucleic_acids objects are closest to object 489 by Euclidean centroid distance?
Return object IDs from nearest to farthest. Rank tied objects by ascending object ID.

Answer calculation:
1. Exclude the anchor from the eligible population.
2. Calculate centroid distances or circle edge distances.
3. Rank by distance, breaking ties by ID, and select the requested number.
4. Return their IDs or the mean of the requested feature.
"""

import numpy as np
import math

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
    distance_type = rng.choice(["centroid", "edge"])
    question_variant = rng.choice(["ids", "mean"])
    feature = None

    if question_variant == "mean":
        feature = rng.choice(FEATURES)

    anchor_object = data.iloc[rng.randrange(len(data))]

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    other_objects = selected_objects[selected_objects.object_id != anchor_object.object_id]
    number_of_objects = rng.randint(2, min(5, len(other_objects)))

    # Question generation
    if distance_type == "edge":
        metric = "circle edge distance"
    else:
        metric = "Euclidean centroid distance"

    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    neighbor_description = (
        f"the {number_of_objects} other {selected_class_text}objects closest to object {anchor_object.object_id} "
        f"by {metric}"
    )
    if question_variant == "ids":
        question = (
            f"Which {number_of_objects} other {selected_class_text}objects are closest to object "
            f"{anchor_object.object_id} by {metric}? "
            "Return object IDs from nearest to farthest."
        )
    else:
        question = f"What is the average {feature} of {neighbor_description}?"

    if distance_type == "edge":
        question = (
            "Assume each object is a circle with its original area. "
            "Overlapping circles have zero edge distance. "
            + question
        )

    question += " Rank tied objects by ascending object ID."

    # Answer generation
    distances = np.linalg.norm(
        (
            other_objects[CENTROID_COLUMNS].to_numpy()
            - anchor_object[CENTROID_COLUMNS].to_numpy(dtype=float)
        ),
        axis=1,
    )

    if distance_type == "edge":
        distances = np.maximum(
            0,
            (
                distances - np.sqrt(other_objects.area.to_numpy() / np.pi)
                - math.sqrt(anchor_object.area / math.pi)
            ),
        )

    nearest_objects = other_objects.assign(distance=distances).sort_values(
        ["distance", "object_id"],
    ).head(
        number_of_objects,
    )

    if question_variant == "ids":
        answer = nearest_objects.object_id.tolist()
    else:
        answer = nearest_objects[feature].mean()

    # Analytical metadata
    columns_used = ["object_id"] + CENTROID_COLUMNS

    if selected_class is not None:
        columns_used.extend(["object_class"])

    methods = ["select"]

    if selected_class is not None:
        methods.extend(["filter"])

    methods.extend(["filter", "euclidean_distance"])

    if distance_type == "edge":
        columns_used.append("area")
        methods = ["select"]

        if selected_class is not None:
            methods.extend(["filter"])

        methods.extend([
            "filter",
            "equivalent_circle",
            "euclidean_distance",
            "subtract",
            "subtract",
            "max",
        ])

    methods.append("rank")

    parameters = dict(
        object_id=int(anchor_object.object_id),
        object_class=selected_class,
        k=number_of_objects,
        distance_type=distance_type,
        target=question_variant,
    )

    if question_variant == "mean":
        columns_used.append(feature)
        methods.append("mean")
        parameters["feature"] = feature

    # Return the Q&A record
    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": parameters,
    }
