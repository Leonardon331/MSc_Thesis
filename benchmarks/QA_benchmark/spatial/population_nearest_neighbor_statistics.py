"""Population nearest-neighbor statistics

Example question:
The image is 5016 pixels wide and 5656 pixels high.
What is the average of the smallest angles between the major axis of each insulin object and
that of its nearest other insulin object, in radians? Use Euclidean centroid distances and only
objects with eccentricity of at least 0.6 in both populations. Break nearest-neighbor ties by
the lowest object ID.

Answer calculation:
1. Select source objects and eligible neighbors, excluding each source itself.
2. Calculate centroid or circle edge distances and find each source's nearest neighbor.
3. For alignment questions, calculate the smallest axial angle to the selected neighbor.
4. Aggregate, compare classes, filter, rank or correlate the per-object measurements.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

STAT_OPERATIONS = {
    "average": "mean",
    "median": "median",
}

FEATURES = ["area", "eccentricity", "solidity", "intensity_mean"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    object_classes = sorted(data.object_class.unique())

    # Parameter sampling
    question_variant = rng.choice([
        "average",
        "median",
        "list",
        "percentage",
        "extreme",
        "ranked mean",
        "correlation",
        "class comparison",
        "orientation",
    ])

    if question_variant == "orientation":
        distance_type = "centroid"
    else:
        distance_type = rng.choice(["centroid", "edge"])

    if distance_type == "centroid":
        metric = "Euclidean centroid distance"
    else:
        metric = "circle edge distance"

    base_columns = ["object_class"] + CENTROID_COLUMNS + ["object_id"]
    methods = ["filter", "euclidean_distance"]

    if distance_type == "edge":
        base_columns.append("area")
        methods.extend(["equivalent_circle", "subtract", "subtract", "max"])

    methods.extend(["filter", "min"])

    if question_variant == "class comparison":
        # Question generation
        question = (
            f"Which object class has the lowest average distance to the nearest other object "
            f"of the same class? Use {metric}s and exclude classes with fewer than two objects."
        )

        if distance_type == "edge":
            question = (
                "Assume each object is a circle with its original area. "
                "Overlapping circles have zero edge distance. "
                + question
            )

        question += " Break ties alphabetically."

        # Answer generation
        class_scores = {}

        for compared_class, selected_objects in data.groupby("object_class", sort=True):
            if len(selected_objects) >= 2:
                class_scores[compared_class] = population_distances(
                    selected_objects,
                    selected_objects,
                    distance_type,
                ).min(
                    axis=1,
                ).mean()

        answer = min(class_scores, key=class_scores.get)

        # Return the Q&A record
        return {
            "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
            "answer": answer,
            "columns": base_columns,
            "operations": ["group"] + methods[1:] + ["mean", "argmin"],
            "parameters": {"variant": question_variant, "distance_type": distance_type},
        }

    # Choose a source class and a target population.
    relation = rng.choice(["within", "cross", "all"])
    selected_class = rng.choice(object_classes)
    source_objects = data[data.object_class == selected_class]

    if relation == "within":
        target_class = selected_class
    elif relation == "cross":
        other_classes = []

        for other_class in object_classes:
            if other_class != selected_class:
                other_classes.append(other_class)

        target_class = rng.choice(other_classes)
    else:
        target_class = None

    target_objects = data

    if target_class is not None:
        target_objects = data[data.object_class == target_class]

    neighbor = "nearest other object"

    if target_class is not None:
        neighbor = f"nearest other {target_class} object"

    if question_variant == "orientation":
        threshold = 0.6
        source_objects = source_objects[source_objects.eccentricity >= threshold]
        target_objects = target_objects[target_objects.eccentricity >= threshold].sort_values(
            "object_id",
        )

        if source_objects.empty or target_objects.empty:
            return None  # No eligible elongated objects.

        distances = population_distances(source_objects, target_objects, "centroid")

        if not np.isfinite(distances.min(axis=1)).all():
            return None  # No eligible other elongated object.

        nearest_indices = distances.argmin(axis=1)
        difference = abs(
            (
                source_objects.orientation.to_numpy()
                - target_objects.orientation.to_numpy()[nearest_indices]
            ),
        ) % np.pi
        angles = np.minimum(difference, np.pi - difference)

        # Question generation
        question = (
            f"What is the average of the smallest angles between the major axis of each "
            f"{selected_class} object and that of its {neighbor}, in radians? "
            f"Use Euclidean centroid distances and only objects with eccentricity "
            f"of at least {threshold} in both populations."
        )

        question += " Break nearest-neighbor ties by the lowest object ID."

        # Answer generation
        answer = angles.mean()

        # Return the Q&A record
        return {
            "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
            "answer": answer,
            "columns": (
                ["object_class", "object_id"] + CENTROID_COLUMNS
                + ["orientation", "eccentricity"]
            ),
            "operations": [
                "filter",
                "euclidean_distance",
                "rank",
                "axial_angle",
                "mean",
            ],
            "parameters": {
                "variant": question_variant,
                "source_class": selected_class,
                "target_class": target_class,
                "distance_type": "centroid",
                "eccentricity_threshold": threshold,
            },
        }

    distances = population_distances(source_objects, target_objects, distance_type).min(axis=1)

    # Summarize the per-object measurements for the selected question variant.
    values = distances
    description = f"distance to the {neighbor}"
    columns_used = base_columns
    base_methods = methods
    parameters = dict(
        variant=question_variant,
        source_class=selected_class,
        target_class=target_class,
        distance_type=distance_type,
    )
    values = np.asarray(values, dtype=float)

    if question_variant in {"average", "median"}:
        # Question generation
        question = (
            f"For {selected_class} objects, what is the {question_variant} {description} "
            f"in pixels?"
        )

        # Answer generation
        statistic_values = pd.Series(values, dtype=float)

        if question_variant == "average":
            answer = statistic_values.mean()
        else:  # question_variant == 'median'

            answer = statistic_values.median()

        methods = [STAT_OPERATIONS[question_variant]]
    elif question_variant in {"list", "percentage"}:
        # Sample a threshold from the feature distribution.
        increment = 10 if distance_type == "centroid" else 1
        threshold = round(float(np.quantile(values, rng.uniform(0.1, 0.9))) / increment) * increment

        selected = values > threshold
        parameters["threshold"] = threshold

        if question_variant == "list":
            # Question generation
            question = (
                f"Which {selected_class} objects have a {description} above "
                f"{threshold} pixels? Return object IDs in ascending order."
            )

            # Answer generation
            answer = sorted(source_objects.object_id.to_numpy()[selected].tolist())
            columns_used = columns_used + ["object_id"]
            methods = ["comparison", "lookup"]
        else:
            # Question generation
            question = (
                f"What percentage of {selected_class} objects have a {description} "
                f"above {threshold} pixels?"
            )

            # Answer generation
            answer = 100 * selected.mean()
            methods = ["comparison", "percentage"]
    elif question_variant in {"extreme", "ranked mean"}:
        ordered = source_objects.assign(_measurement=values).sort_values(
            ["_measurement", "object_id"],
            ascending=[False, True],
        )
        columns_used = columns_used + ["object_id"]

        if question_variant == "extreme":
            # Question generation
            question = (
                f"Which {selected_class} object has the largest {description}? "
                f"Return its object ID."
            )

            # Answer generation
            answer = int(ordered.iloc[0].object_id)
            methods = ["rank"]
        else:
            feature = rng.choice(FEATURES)
            number_of_objects = min(5, len(source_objects))

            # Question generation
            question = (
                f"What is the average {feature} of the {number_of_objects} {selected_class} "
                f"objects with the largest {description}?"
            )

            # Answer generation
            answer = ordered.head(number_of_objects)[feature].mean()
            methods = ["rank", "mean"]
            columns_used.append(feature)
            parameters.update(feature=feature, k=number_of_objects)
    else:
        feature = rng.choice(FEATURES)
        method = rng.choice(["pearson", "spearman"])

        # Question generation
        question = (
            f"Across {selected_class} objects, what is the {method} correlation between "
            f"{feature} and the {description}?"
        )

        # Answer generation
        answer = pd.Series(values).corr(
            pd.Series(source_objects[feature].to_numpy()),
            method=method,
        )
        columns_used = columns_used + [feature]
        methods = [method]
        parameters.update(feature=feature, correlation=method)

    # Complete the question.
    question += f" Use {metric}s."
    if distance_type == "edge":
        question = (
            "Assume each object is a circle with its original area. "
            "Overlapping circles have zero edge distance. "
            + question
        )

    if question_variant in {"extreme", "ranked mean"}:
        question += " Rank tied objects by ascending object ID."

    # Return the Q&A record

    return {
        "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
        "answer": answer,
        "columns": columns_used,
        "operations": base_methods + methods,
        "parameters": parameters,
    }


# Geometry calculation used by this subtype.

def population_distances(source_objects, target_objects, distance_type):
    distances = cdist(source_objects[CENTROID_COLUMNS], target_objects[CENTROID_COLUMNS])

    if distance_type == "edge":
        distances = np.maximum(0, (
            distances
            - np.sqrt(source_objects.area.to_numpy() / np.pi)[:, None]
        )
                               - np.sqrt(target_objects.area.to_numpy() / np.pi)[None, :])

    distances[source_objects.object_id.to_numpy()[:, None] == target_objects.object_id.to_numpy()[None, :]] = np.inf

    return distances
