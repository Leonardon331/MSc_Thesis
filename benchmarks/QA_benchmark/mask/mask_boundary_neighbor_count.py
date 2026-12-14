"""Mask neighbors within a boundary distance

Example question:
How many other object masks are within 6 pixels of mask 473, measured by minimum Euclidean
distance between mask boundaries?

Answer calculation:
1. Identify eligible masks other than the anchor mask.
2. Extract four-connected boundaries; use bounding-box distances to exclude distant
   candidates.
3. Find the minimum boundary pixel-center distance to each remaining mask.
4. Count masks at or below the stated radius.
"""

import numpy as np
from scipy.spatial import cKDTree
from scipy.ndimage import binary_erosion
from scipy.ndimage import find_objects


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

    anchor_object = data.iloc[rng.randrange(len(data))]
    anchor_id = int(anchor_object.object_id)

    # Choose one class, or use all objects.
    selected_class = rng.choice(sorted(data.object_class.unique()) + [None])
    selected_objects = data

    if selected_class is not None:
        selected_objects = data[data.object_class == selected_class]

    candidate_ids = selected_objects.loc[
        selected_objects.object_id != anchor_id,
        "object_id",
    ].to_numpy(
        dtype=int,
    )

    nearest_distance = nearest_mask_distance(
        anchor_id,
        candidate_ids,
        labels=labels,
        object_slices=object_slices,
        boxes=boxes,
        boundary_trees=boundary_trees,
    )

    # Sample a search radius around the nearest-mask distance.
    radius = max(1, round(nearest_distance * rng.uniform(0.5, 2)))
    source_box = boxes[anchor_id - 1]
    target_boxes = boxes[candidate_ids - 1]
    box_gaps = np.maximum(
        0,
        np.maximum(source_box[:2] - target_boxes[:, 2:], target_boxes[:, :2] - source_box[2:]),
    )
    nearby_ids = candidate_ids[np.linalg.norm(box_gaps, axis=1) <= radius]
    row_slice, column_slice = object_slices[anchor_id - 1]
    mask = labels[row_slice, column_slice] == anchor_id
    boundary_points = (
        np.argwhere(mask & ~binary_erosion(mask))
        + [row_slice.start, column_slice.start]
    )
    count = 0

    for target_id in nearby_ids:
        if target_id not in boundary_trees:
            row_slice, column_slice = object_slices[target_id - 1]
            mask = labels[row_slice, column_slice] == target_id
            target_boundary = (
                np.argwhere(mask & ~binary_erosion(mask))
                + [row_slice.start, column_slice.start]
            )
            boundary_trees[target_id] = cKDTree(target_boundary)

        distance = boundary_trees[target_id].query(boundary_points)[0].min()

        if distance <= radius:
            count += 1

    # Question generation
    if selected_class is not None:
        selected_class_text = selected_class + " "
    else:
        selected_class_text = ""

    question = (
        f"How many other {selected_class_text}object masks are within {radius} pixels of "
        f"mask {anchor_id}, measured by minimum Euclidean distance between mask boundaries?"
    )

    # Answer generation
    answer = int(count)

    # Analytical metadata
    columns_used = []

    if selected_class is not None:
        columns_used.extend(["object_id", "object_class"])

    methods = []
    methods.append("select_mask")

    if selected_class is not None:
        methods.append("filter")

    methods.extend(["filter", "minimum_distance", "comparison", "count"])

    return {
        "text": question,
        "answer": answer,
        "columns": columns_used,
        "operations": methods,
        "parameters": {
            "object_id": anchor_id,
            "object_class": selected_class,
            "radius": radius,
        },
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
