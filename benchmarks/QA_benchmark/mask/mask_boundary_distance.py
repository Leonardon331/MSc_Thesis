"""Mask boundary distance

Example question:
What is the median distance from each nucleic_acids mask to its nearest insulin mask, measured
by the minimum Euclidean distance between their boundary pixels?

Answer calculation:
1. Extract mask boundary pixels using four-connected erosion.
2. Find the minimum Euclidean distance between boundary pixel centers.
3. For the population variant, find each source mask's nearest eligible mask and aggregate the
   distances.
"""

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
from scipy.ndimage import find_objects

STAT_OPERATIONS = {
    "average": "mean",
    "median": "median",
}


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
    boundary_trees = {}
    object_classes = sorted(data.object_class.unique())

    question_variant = rng.choice(["pair", "population"])

    if question_variant == "population":
        class1, class2 = rng.sample(object_classes, 2)
        source_ids = data[data.object_class == class1].object_id.to_numpy()
        target_ids = data[data.object_class == class2].object_id.to_numpy()
        distances = []

        for object_id in source_ids:
            distance = nearest_mask_distance(
                int(object_id),
                target_ids,
                labels=labels,
                object_slices=object_slices,
                boxes=boxes,
                boundary_trees=boundary_trees,
            )
            distances.append(distance)

        method = rng.choice(["average", "median"])

        # Question generation
        question = (
            f"What is the {method} distance from each {class1} mask to its nearest {class2} "
            f"mask, measured by the minimum Euclidean distance between their boundary pixels?"
        )
        values = pd.Series(distances, dtype=float)

        if method == "average":
            # Answer generation
            answer = values.mean()
        else:  # method == 'median'

            # Answer generation
            answer = values.median()

        # Return the Q&A record
        return {
            "text": question,
            "answer": answer,
            "columns": ["object_id", "object_class"],
            "operations": [
                "filter",
                "select_mask",
                "boundary_extraction",
                "minimum_distance",
                STAT_OPERATIONS[method],
            ],
            "parameters": {
                "variant": question_variant,
                "source_class": class1,
                "target_class": class2,
                "method": method,
            },
        }

    sampled_objects = []

    for row_index in rng.sample(range(len(data)), 2):
        sampled_objects.append(data.iloc[row_index])

    object1, object2 = sampled_objects
    object_id1, object_id2 = sorted([int(object1.object_id), int(object2.object_id)])

    # Question generation
    question = (
        f"What is the minimum Euclidean distance between the boundaries of masks "
        f"{object_id1} and {object_id2}?"
    )

    # Answer generation
    # A spatial tree avoids constructing a large boundary-distance matrix.
    boundaries = []

    for object_id in (object_id1, object_id2):
        row_slice, column_slice = object_slices[object_id - 1]
        mask = labels[row_slice, column_slice] == object_id
        boundary_points = (
            np.argwhere(mask & ~binary_erosion(mask))
            + [row_slice.start, column_slice.start]
        )
        boundaries.append(boundary_points)

    boundary_tree = cKDTree(boundaries[0])
    distance = boundary_tree.query(boundaries[1])[0].min()

    # Return the Q&A record
    return {
        "text": question,
        "answer": distance,
        "columns": [],
        "operations": [
            "select_mask",
            "select_mask",
            "boundary_extraction",
            "boundary_extraction",
            "minimum_distance",
        ],
        "parameters": {"object_id1": object_id1, "object_id2": object_id2},
    }


# Geometry calculation used by this subtype.

def nearest_mask_distance(object_id, candidate_ids, *, labels, object_slices, boxes, boundary_trees):
    candidate_ids = np.asarray(candidate_ids, dtype=int)
    candidate_ids = candidate_ids[candidate_ids != object_id]
    source_box = boxes[object_id - 1]
    target_boxes = boxes[candidate_ids - 1]
    box_gaps = np.maximum(
        0,
        np.maximum(source_box[:2] - target_boxes[:, 2:], target_boxes[:, :2] - source_box[2:]),
    )
    distance_lower_bounds = np.linalg.norm(box_gaps, axis=1)
    minimum_distance = np.inf
    row_slice, column_slice = object_slices[object_id - 1]
    mask = labels[row_slice, column_slice] == object_id
    boundary_points = (
        np.argwhere(mask & ~binary_erosion(mask))
        + [row_slice.start, column_slice.start]
    )

    # Once a bounding-box lower bound exceeds the best exact distance, stop searching.
    for candidate_index in np.argsort(distance_lower_bounds):
        if distance_lower_bounds[candidate_index] >= minimum_distance:
            break

        target_id = int(candidate_ids[candidate_index])

        if target_id not in boundary_trees:
            row_slice, column_slice = object_slices[target_id - 1]
            mask = labels[row_slice, column_slice] == target_id
            target_boundary = (
                np.argwhere(mask & ~binary_erosion(mask))
                + [row_slice.start, column_slice.start]
            )
            boundary_trees[target_id] = cKDTree(target_boundary)

        nearest_distances = boundary_trees[target_id].query(boundary_points)[0]
        minimum_distance = min(minimum_distance, nearest_distances.min())

    return minimum_distance
