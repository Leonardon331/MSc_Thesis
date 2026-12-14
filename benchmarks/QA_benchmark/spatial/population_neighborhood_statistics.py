"""Population neighborhood statistics

Example question:
The image is 5016 pixels wide and 5656 pixels high.
Which object class has the highest average number of same-class neighbors within a radius of
90 pixels? Use centroid distances and exclude self-comparisons. Break ties alphabetically.

Answer calculation:
1. Select source objects and eligible target objects.
2. Calculate centroid distances, excluding each source itself.
3. Count eligible neighbors at or below the stated radius for each source.
4. Aggregate, compare classes, filter, rank or correlate the counts as requested.
"""

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.spatial import cKDTree

CENTROID_COLUMNS = ["centroid_x", "centroid_y"]

STAT_OPERATIONS = {
    "average": "mean",
    "median": "median",
}

FEATURES = ["area", "eccentricity", "solidity", "intensity_mean"]


def generate_question(data, rng, labels):
    HEIGHT, WIDTH = labels.shape

    # Parameter sampling
    local_centroid_spacing = cKDTree(data[CENTROID_COLUMNS]).query(data[CENTROID_COLUMNS], k=2)[0][
        :,
        1,
    ]
    local_centroid_spacing = local_centroid_spacing[
        np.isfinite(local_centroid_spacing)
        & (local_centroid_spacing > 0)
    ]
    object_classes = sorted(data.object_class.unique())

    question_variant = rng.choice([
        "average",
        "median",
        "list",
        "percentage",
        "extreme",
        "ranked mean",
        "correlation",
        "class comparison",
    ])

    # Scale the neighborhood to typical local spacing in the mosaic, not distant classes.
    if not len(local_centroid_spacing):
        return None  # No positive local centroid spacing.

    radius = float(rng.choice(local_centroid_spacing)) * rng.choice([1.5, 2, 3])
    radius = max(10, round(radius / 10) * 10)
    base_columns = ["object_class", "object_id"] + CENTROID_COLUMNS
    methods = [
        "filter",
        "euclidean_distance",
        "filter",
        "comparison",
        "count",
    ]

    if question_variant == "class comparison":
        # Question generation
        question = (
            f"Which object class has the highest average number of same-class neighbors "
            f"within a radius of {radius} pixels? Use centroid distances and exclude self-comparisons."
        )

        question += " Break ties alphabetically."

        # Answer generation
        class_scores = {}

        for compared_class, selected_objects in data.groupby("object_class", sort=True):
            class_scores[compared_class] = (population_distances(
                selected_objects,
                selected_objects,
                "centroid",
            ) <= radius).sum(
                axis=1,
            ).mean()

        answer = max(class_scores, key=class_scores.get)

        # Return the Q&A record
        return {
            "text": f"The image is {WIDTH} pixels wide and {HEIGHT} pixels high. " + question,
            "answer": answer,
            "columns": base_columns,
            "operations": ["group"] + methods[1:] + ["mean", "argmax"],
            "parameters": {"variant": question_variant, "radius": radius},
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

    # Only compute source-to-target distances for the selected population variant.
    counts = (population_distances(source_objects, target_objects, "centroid") <= radius).sum(
        axis=1,
    )

    # Summarize the per-object measurements for the selected question variant.
    values = counts
    description = f"other objects within a radius of {radius} pixels"

    if target_class is not None:
        description = f"other {target_class} objects within a radius of {radius} pixels"
    columns_used = base_columns
    base_methods = methods
    parameters = dict(
        variant=question_variant,
        source_class=selected_class,
        target_class=target_class,
        radius=radius,
    )
    values = np.asarray(values, dtype=float)

    if question_variant in {"average", "median"}:
        # Question generation
        question = (
            f"What is the {question_variant} number of {description} per "
            f"{selected_class} object?"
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
        threshold = round(float(np.quantile(values, rng.uniform(0.1, 0.9))))

        selected = values > threshold
        parameters["threshold"] = threshold

        if question_variant == "list":
            # Question generation
            question = (
                f"Which {selected_class} objects have more than {threshold} {description}? "
                f"Return object IDs in ascending order."
            )

            # Answer generation
            answer = sorted(source_objects.object_id.to_numpy()[selected].tolist())
            columns_used = columns_used + ["object_id"]
            methods = ["comparison", "lookup"]
        else:
            # Question generation
            question = (
                f"What percentage of {selected_class} objects have more than {threshold} "
                f"{description}?"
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
                f"Which {selected_class} object has the most {description}? "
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
                f"objects with the most {description}?"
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
            f"{feature} and the number of {description}?"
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
    question += " Use centroid distances."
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
