"""Boundary proximity or contact fraction

Example question:
For exocrine_granules objects, what is the average percentage of mask boundary pixels
touching other glucagon masks per object?

Answer calculation:
1. Extract the source mask's four-connected boundary pixels.
2. Use a distance transform to find their distances to eligible other mask pixels.
3. Calculate the percentage at or below the stated radius (1 pixel for edge contact).
4. For population questions, summarize, filter, rank or correlate these percentages as
   requested.
"""

import numpy as np
import pandas as pd
import math
from scipy.ndimage import binary_erosion
from scipy.ndimage import distance_transform_edt
from scipy.ndimage import find_objects

STAT_OPERATIONS = {
    "average": "mean",
    "median": "median",
}

FEATURES = ["area", "eccentricity", "solidity", "intensity_mean"]


def generate_question(data, rng, labels):
    # Parameter sampling
    object_slices = find_objects(labels)

    # Bounding boxes restrict the search to masks that may be nearby.
    bounding_boxes = []

    for row_slice, column_slice in object_slices:
        bounding_boxes.append(
            [row_slice.start, column_slice.start, row_slice.stop - 1, column_slice.stop - 1],
        )

    boxes = np.array(bounding_boxes)
    HEIGHT, WIDTH = labels.shape
    object_classes = sorted(data.object_class.unique())

    question_variant = rng.choice([
        "individual",
        "average",
        "median",
        "list",
        "percentage",
        "extreme",
        "ranked mean",
        "correlation",
        "class comparison",
    ])
    proximity = rng.choice(["contact", "distance"])

    if proximity == "contact":
        radius = 1
    else:
        radius = rng.choice([3, 5, 10, 15])

    base_columns = ["object_id", "object_class"]
    methods = [
        "filter",
        "select_mask",
        "boundary_extraction",
        "distance_transform",
        "comparison",
        "percentage",
    ]

    if question_variant == "class comparison":
        # Question generation
        if radius == 1:
            proximity_description = "touching another mask"
        else:
            proximity_description = f"within {radius} pixels of another mask"

        question = (
            "Which object class has the highest average percentage of mask boundary pixels "
            f"{proximity_description}?"
        )

        question += " Break ties alphabetically."

        # Answer generation
        class_scores = {}
        all_object_ids = data.object_id.to_numpy()

        for compared_class, selected_objects in data.groupby("object_class", sort=True):
            fractions = []

            for source_id in selected_objects.object_id:
                fractions.append(
                    boundary_fraction(
                        int(source_id),
                        all_object_ids,
                        radius,
                        labels=labels,
                        HEIGHT=HEIGHT,
                        WIDTH=WIDTH,
                        object_slices=object_slices,
                        boxes=boxes,
                    ),
                )

            class_scores[compared_class] = np.mean(fractions)

        answer = max(class_scores, key=class_scores.get)

        # Return the Q&A record
        return {
            "text": question,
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

    target_ids = target_objects.object_id.to_numpy()

    if target_class is None:
        target_text = "other object masks"
    else:
        target_text = f"other {target_class} masks"

    if radius == 1:
        proximity_description = f"touching {target_text}"
    else:
        proximity_description = f"within {radius} pixels of {target_text}"

    if question_variant == "individual":
        selected_object = source_objects.iloc[rng.randrange(len(source_objects))]
        source_id = int(selected_object.object_id)

        # Question generation
        question = (
            f"What percentage of the mask boundary pixels of object {source_id} are "
            f"{proximity_description}?"
        )

        # Answer generation
        answer = (
            100
            * boundary_fraction(
                source_id,
                target_ids,
                radius,
                labels=labels,
                HEIGHT=HEIGHT,
                WIDTH=WIDTH,
                object_slices=object_slices,
                boxes=boxes,
            )
        )

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": base_columns,
            "operations": ["select"] + methods,
            "parameters": {
                "variant": question_variant,
                "source_class": selected_class,
                "target_class": target_class,
                "object_id": source_id,
                "radius": radius,
            },
        }

    values = []

    for source_id in source_objects.object_id:
        values.append(
            (
                100
                * boundary_fraction(
                    int(source_id),
                    target_ids,
                    radius,
                    labels=labels,
                    HEIGHT=HEIGHT,
                    WIDTH=WIDTH,
                    object_slices=object_slices,
                    boxes=boxes,
                )
            ),
        )

    # Summarize the per-object measurements for the selected question variant.
    description = f"percentage of mask boundary pixels {proximity_description}"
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
            f"For {selected_class} objects, what is the {question_variant} percentage of "
            f"mask boundary pixels {proximity_description} per object?"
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
        threshold = round(float(np.quantile(values, rng.uniform(0.1, 0.9))) / 5) * 5

        selected = values > threshold
        parameters["threshold"] = threshold

        if question_variant == "list":
            # Question generation
            question = (
                f"Which {selected_class} objects have more than {threshold}% of their "
                f"mask boundary pixels {proximity_description}? Return object IDs in ascending order."
            )

            # Answer generation
            answer = sorted(source_objects.object_id.to_numpy()[selected].tolist())
            columns_used = columns_used + ["object_id"]
            methods = ["comparison", "lookup"]
        else:
            # Question generation
            question = (
                f"What percentage of {selected_class} objects have more than {threshold}% "
                f"of their mask boundary pixels {proximity_description}?"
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
                f"Which {selected_class} object has the highest {description}? "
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
                f"objects with the highest {description}?"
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
    if question_variant in {"extreme", "ranked mean"}:
        question += " Rank tied objects by ascending object ID."

    # Return the Q&A record

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": base_methods + methods,
        "parameters": parameters,
    }


# Geometry calculation used by this subtype.

def boundary_fraction(
    object_id,
    candidate_ids,
    radius,
    *,
    labels,
    HEIGHT,
    WIDTH,
    object_slices,
    boxes,
):
    """Fraction of source boundary pixels near any eligible other mask."""
    row_slice, column_slice = object_slices[object_id - 1]
    mask = labels[row_slice, column_slice] == object_id
    boundary_points = (
        np.argwhere(mask & ~binary_erosion(mask))
        + [row_slice.start, column_slice.start]
    )
    candidate_ids = np.asarray(candidate_ids, dtype=int)
    candidate_ids = candidate_ids[candidate_ids != object_id]
    source_box = boxes[object_id - 1]
    target_boxes = boxes[candidate_ids - 1]
    box_gaps = np.maximum(
        0,
        np.maximum(source_box[:2] - target_boxes[:, 2:], target_boxes[:, :2] - source_box[2:]),
    )
    candidate_ids = candidate_ids[np.linalg.norm(box_gaps, axis=1) <= radius]

    if not len(candidate_ids):
        return 0.0

    padding = math.ceil(radius)
    y0 = max(0, row_slice.start - padding)
    x0 = max(0, column_slice.start - padding)
    y1 = min(HEIGHT, row_slice.stop + padding)
    x1 = min(WIDTH, column_slice.stop + padding)
    target_mask = np.isin(labels[y0:y1, x0:x1], candidate_ids)

    if not target_mask.any():
        return 0.0

    # Distance to the nearest occupied target pixel, in pixel-center units.
    distances = distance_transform_edt(~target_mask)

    return float(
        np.mean(distances[boundary_points[:, 0] - y0, boundary_points[:, 1] - x0] <= radius),
    )
