"""Reusable analytical functions for object-feature tables and selected binary masks.

Independent of question generation and future agent frameworks.
"""

from pathlib import Path

import numpy as np

import pandas as pd

from skimage.draw import line




# =================================================================
# 1. Object retrieval and selection
# =================================================================



def _filter_by_value(df: pd.DataFrame, column: str, value) -> pd.DataFrame:
    """Filter rows by an exact value in an existing column."""
    if column not in df.columns:
        raise ValueError(f"Column {column!r} is not present in the data.")
    return df[df[column] == value]



def filter_objects(df: pd.DataFrame, category: str | None = None,
                   category_column: str = "object_class") -> pd.DataFrame:
    """Filter any categorical column (the original notebook uses 'object_class')."""
    return df if category is None else _filter_by_value(df, category_column, category)



def filter_numeric(df: pd.DataFrame, feature: str, comparison: str,
                   threshold: float) -> pd.DataFrame:
    """Select objects above or at/below a numerical threshold."""
    _require_numeric_feature(df, feature)
    if comparison == ">":
        return df[df[feature] > threshold]
    if comparison == "<=":
        return df[df[feature] <= threshold]
    raise ValueError("Comparison must be '>' or '<='.")


def get_object(df: pd.DataFrame, object_id: int) -> pd.Series:
    """Return the row for a unique object ID; raise if absent."""
    matches = df[df["object_id"] == object_id]
    if matches.empty:
        raise ValueError(f"Object ID {object_id} is unavailable.")
    return matches.iloc[0]



def find_first_matching_id(df: pd.DataFrame, feature: str, comparison: str, value) -> int:
    """Return the lowest matching object ID, or 0 if none match.

    Supported comparisons: <, >, ==."""
    if feature not in df.columns:
        raise ValueError(f"Feature {feature!r} is not a column in the data.")
    if comparison not in ("<", ">", "=="):
        raise ValueError("Comparison must be '<', '>' or '=='.")
    try:
        if comparison == "<":
            matches = df[df[feature] < value]
        elif comparison == ">":
            matches = df[df[feature] > value]
        else:
            matches = df[df[feature] == value]
    except TypeError as error:
        raise ValueError(f"Cannot compare {feature!r} with {value!r}.") from error
    return int(matches["object_id"].min()) if not matches.empty else 0



def get_extreme_object(df: pd.DataFrame, feature: str,
                       extreme: str = "smallest", rank: int = 1) -> pd.Series:
    """Select a ranked numeric extreme; break ties by ascending object ID.

    Rank is one-based, and extreme is "smallest" or "largest"."""
    if df.empty or rank < 1 or rank > len(df) or extreme not in ("smallest", "largest"):
        raise ValueError("No object available for the requested rank or extreme.")
    _require_numeric_feature(df, feature)
    ordered = df.sort_values(
        [feature, "object_id"], ascending=[extreme == "smallest", True]
    )
    return ordered.iloc[rank - 1]




# =================================================================
# 2. Descriptive statistics and arithmetic
# =================================================================



def _require_numeric_feature(df: pd.DataFrame, feature: str | None) -> None:
    """Require an existing numeric feature column."""
    if feature not in df.columns:
        raise ValueError(f"Feature {feature!r} is not a column in the data.")
    if not pd.api.types.is_numeric_dtype(df[feature]):
        raise ValueError(f"Feature {feature!r} must contain numeric values.")



def calculate_aggregation(df: pd.DataFrame, method: str, feature: str | None = None) -> int | float:
    """Count objects or aggregate a numeric feature.

    Quartiles use linear interpolation. Sample statistics use ddof=1."""
    if method == "count":
        return int(len(df))
    if df.empty:
        raise ValueError("Aggregation needs a nonempty group.")
    _require_numeric_feature(df, feature)
    values = df[feature]
    if method == "total":
        return float(values.sum())
    if method == "average":
        return float(values.mean())
    if method == "median":
        return float(values.median())
    if method == "lower quartile (linear interpolation)":
        return float(values.quantile(0.25, interpolation="linear"))
    if method == "upper quartile (linear interpolation)":
        return float(values.quantile(0.75, interpolation="linear"))
    if method not in ("sample standard deviation", "sample variance"):
        raise ValueError(f"Unknown aggregation: {method}")
    if len(values) < 2:
        raise ValueError("Sample statistics need at least two observations.")
    if method == "sample standard deviation":
        return float(values.std(ddof=1))
    if method == "sample variance":
        return float(values.var(ddof=1))



def calculate_arithmetic(value1: float, value2: float, operation: str) -> float:
    """Apply sum, absolute difference, product or quotient to two values."""
    if operation == "sum":
        return float(value1 + value2)
    if operation == "absolute difference":
        return float(abs(value1 - value2))
    if operation == "product":
        return float(value1 * value2)
    if operation == "quotient":
        if value2 == 0:
            raise ValueError("Cannot divide by zero.")
        return float(value1 / value2)
    raise ValueError(f"Unknown operation: {operation}")



def calculate_percentage(part: float, whole: float, decimals: int = 3) -> float:
    """Percentage of a nonzero whole, rounded to the requested decimal places."""
    if whole == 0:
        raise ValueError("A percentage requires a nonzero denominator.")
    return round(100 * part / whole, decimals)



def calculate_iqr(df: pd.DataFrame, feature: str) -> float:
    """Interquartile range using pandas' linear quartile interpolation."""
    _require_numeric_feature(df, feature)
    if df.empty:
        raise ValueError("IQR requires observations.")
    return float(df[feature].quantile(0.75) - df[feature].quantile(0.25))




# =================================================================
# 3. Statistical analysis
# =================================================================



def calculate_correlation(df: pd.DataFrame, method: str,
                          feature1: str, feature2: str) -> float:
    """Calculate Pearson or Spearman correlation between two numeric features."""
    if method not in ("pearson", "spearman") or len(df) < 2:
        raise ValueError("Correlation requires at least two observations.")
    _require_numeric_feature(df, feature1)
    _require_numeric_feature(df, feature2)
    answer = df[feature1].corr(df[feature2], method=method)
    if not np.isfinite(answer):
        raise ValueError("Correlation is undefined for this group.")
    return float(answer)



def calculate_linear_regression(df: pd.DataFrame, x_feature: str,
                                y_feature: str) -> dict[str, float]:
    """Fit ordinary least squares with an intercept; return slope, intercept and R²."""
    from scipy.stats import linregress

    _require_numeric_feature(df, x_feature)
    _require_numeric_feature(df, y_feature)
    if len(df) < 3:
        raise ValueError("Linear regression requires at least three observations.")
    x, y = df[x_feature].to_numpy(dtype=float), df[y_feature].to_numpy(dtype=float)
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.ptp(x) == 0 or np.ptp(y) == 0:
        raise ValueError("Regression requires finite, varying numerical features.")
    fit = linregress(x, y)
    return {"slope": float(fit.slope), "intercept": float(fit.intercept),
            "r_squared": float(fit.rvalue ** 2)}




# =================================================================
# 4. Spatial analysis
# =================================================================



def get_quadrant_objects(df: pd.DataFrame, quadrant: int | None,
                         image_shape: tuple[int, int]) -> pd.DataFrame:
    """Filter by centroid quadrant (1 top-right, 2 top-left, 3 bottom-left, 4 bottom-right).

    Centerline points belong to the right/bottom half; None means the whole image."""
    if quadrant is None:
        return df
    if quadrant not in (1, 2, 3, 4):
        raise ValueError("Quadrant must be 1–4 or None.")
    height, width = image_shape
    right = df["centroid_x"] >= width / 2
    bottom = df["centroid_y"] >= height / 2
    masks = {
        1: right & ~bottom,
        2: ~right & ~bottom,
        3: ~right & bottom,
        4: right & bottom,
    }
    return df[masks[quadrant]]



def select_objects(df: pd.DataFrame, category: str | None, quadrant: int | None,
                   image_shape: tuple[int, int], category_column: str = "object_class") -> pd.DataFrame:
    """Filter by configurable category and centroid quadrant (either may be None)."""
    return filter_objects(get_quadrant_objects(df, quadrant, image_shape),
                          category, category_column)



def centroid(obj: pd.Series) -> np.ndarray:
    """Return the object centroid as [x, y]."""
    return np.array([obj["centroid_x"], obj["centroid_y"]], dtype=float)



def euclidean_distance(point1: np.ndarray, point2: np.ndarray) -> float:
    """Return the Euclidean distance between two points."""
    return float(np.linalg.norm(point1 - point2))



def pairwise_distances(df: pd.DataFrame) -> np.ndarray:
    """Return centroid distances for each unordered pair of distinct objects."""
    points = df[["centroid_x", "centroid_y"]].to_numpy()
    if len(points) < 2:
        raise ValueError("At least two objects are needed.")
    i, j = np.triu_indices(len(points), k=1)
    return np.linalg.norm(points[i] - points[j], axis=1)



def summarize_distances(df: pd.DataFrame, method: str) -> float:
    """Summarize pairwise centroid distances; sample statistics use ddof=1."""
    distances = pairwise_distances(df)
    if method == "minimum":
        return float(distances.min())
    if method == "maximum":
        return float(distances.max())
    if method == "average":
        return float(distances.mean())
    if method == "median":
        return float(np.median(distances))
    if len(distances) < 2:
        raise ValueError("Sample statistics need at least two distinct pairs.")
    if method == "sample variance":
        return float(distances.var(ddof=1))
    if method == "sample standard deviation":
        return float(distances.std(ddof=1))
    raise ValueError(f"Unknown distance statistic: {method}")



def find_distance_pair(first: pd.DataFrame, second: pd.DataFrame,
                       extreme: str) -> tuple[pd.Series, pd.Series]:
    """Find the nearest or farthest distinct pair across two object groups.

    Ties prefer lower object IDs. Identical groups use unordered pairs."""
    if extreme not in ("minimum", "maximum"):
        raise ValueError("Distance extreme must be minimum or maximum.")
    first = first.sort_values("object_id")
    second = second.sort_values("object_id")
    if first.empty or second.empty:
        raise ValueError("Both groups must be nonempty.")

    a = first[["centroid_x", "centroid_y"]].to_numpy()
    b = second[["centroid_x", "centroid_y"]].to_numpy()
    same_group = first["object_id"].tolist() == second["object_id"].tolist()
    if same_group:
        i, j = np.triu_indices(len(first), k=1)
    else:
        i, j = np.indices((len(first), len(second)))
        i, j = i.ravel(), j.ravel()
        keep = first["object_id"].to_numpy()[i] != second["object_id"].to_numpy()[j]
        i, j = i[keep], j[keep]
    if len(i) == 0:
        raise ValueError("No pair of distinct objects exists.")
    distances = np.linalg.norm(a[i] - b[j], axis=1)
    index = int(np.argmin(distances) if extreme == "minimum" else np.argmax(distances))
    return first.iloc[i[index]], second.iloc[j[index]]



def circle_radii(df: pd.DataFrame) -> np.ndarray:
    """Calculate radius sqrt(area/pi) for each modeled circle."""
    return np.sqrt(df["area"].to_numpy() / np.pi)



def circle_quadrant_position(df: pd.DataFrame, quadrant: int,
                             image_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Return (fully_inside, intersects) for modeled circles and a quadrant.

    Mere external tangency does not count as intersection."""
    height, width = image_shape
    bounds = {
        1: (width / 2, width, 0, height / 2),
        2: (0, width / 2, 0, height / 2),
        3: (0, width / 2, height / 2, height),
        4: (width / 2, width, height / 2, height),
    }
    x_min, x_max, y_min, y_max = bounds[quadrant]
    x = df["centroid_x"].to_numpy()
    y = df["centroid_y"].to_numpy()
    r = circle_radii(df)
    fully = (x - r >= x_min) & (x + r <= x_max) & (y - r >= y_min) & (y + r <= y_max)
    closest_x = np.clip(x, x_min, x_max)
    closest_y = np.clip(y, y_min, y_max)
    intersects = (x - closest_x) ** 2 + (y - closest_y) ** 2 < r ** 2
    return fully, intersects



def circles_overlapping_any(df: pd.DataFrame) -> np.ndarray:
    """Flag modeled circles overlapping another circle in this DataFrame.

    Self-overlap and external tangency do not count."""
    points = df[["centroid_x", "centroid_y"]].to_numpy()
    radii = circle_radii(df)
    overlaps = np.zeros(len(df), dtype=bool)
    for i in range(len(df)):
        distances = np.linalg.norm(points - points[i], axis=1)
        overlapping = distances < radii + radii[i]
        overlapping[i] = False  # Never compare a circle to itself.
        overlaps[i] = overlapping.any()
    return overlaps



def objects_crossed_by_line(df: pd.DataFrame, start: np.ndarray,
                            end: np.ndarray) -> pd.DataFrame:
    """Select modeled circles intersected by a finite line segment.

    Mere tangency does not count."""
    vector = end - start
    length_squared = float(np.dot(vector, vector))
    if length_squared == 0:
        raise ValueError("A line segment needs different endpoint coordinates.")
    points = df[["centroid_x", "centroid_y"]].to_numpy()
    t = np.sum((points - start) * vector, axis=1) / length_squared
    closest = start + np.clip(t, 0, 1)[:, None] * vector
    distance = np.linalg.norm(points - closest, axis=1)
    return df[distance < circle_radii(df)]




# =================================================================
# 5. Actual-mask analysis
# =================================================================



def _quadrant_bounds(quadrant: int, image_shape: tuple[int, int]) -> tuple[int, int, int, int]:
    """Return half-open pixel bounds (top, bottom, left, right)."""
    height, width = image_shape
    middle_y, middle_x = (height + 1) // 2, (width + 1) // 2
    bounds = {
        1: (0, middle_y, middle_x, width),
        2: (0, middle_y, 0, middle_x),
        3: (middle_y, height, 0, middle_x),
        4: (middle_y, height, middle_x, width),
    }
    if quadrant not in bounds:
        raise ValueError("Quadrant must be 1–4.")
    return bounds[quadrant]



def mask_quadrant_pixels(store: dict, object_id: int, quadrant: int,
                         image_shape: tuple[int, int]) -> int:
    """Number of true pixels from a mask in the specified image quadrant."""
    row, col, mask = store[object_id]
    top, bottom, left, right = _quadrant_bounds(quadrant, image_shape)
    top, bottom = max(top, row), min(bottom, row + mask.shape[0])
    left, right = max(left, col), min(right, col + mask.shape[1])
    if top >= bottom or left >= right:
        return 0
    return int(np.count_nonzero(mask[top-row:bottom-row, left-col:right-col]))



def mask_overlap_pixels(store: dict, first_id: int, second_id: int,
                        quadrant: int | None = None,
                        image_shape: tuple[int, int] | None = None) -> int:
    """Shared true pixels of two masks, optionally restricted to a quadrant."""
    if first_id == second_id:
        raise ValueError("Mask overlap requires two distinct objects.")
    r1, c1, a = store[first_id]
    r2, c2, b = store[second_id]
    top, left = max(r1, r2), max(c1, c2)
    bottom = min(r1 + a.shape[0], r2 + b.shape[0])
    right = min(c1 + a.shape[1], c2 + b.shape[1])
    if quadrant is not None:
        if image_shape is None:
            raise ValueError("image_shape is required for a quadrant restriction.")
        qt, qb, ql, qr = _quadrant_bounds(quadrant, image_shape)
        top, bottom, left, right = max(top, qt), min(bottom, qb), max(left, ql), min(right, qr)
    if top >= bottom or left >= right:
        return 0
    a_part = a[top-r1:bottom-r1, left-c1:right-c1]
    b_part = b[top-r2:bottom-r2, left-c2:right-c2]
    return int(np.count_nonzero(a_part & b_part))



def overlapping_mask_pairs(store: dict) -> list[tuple[int, int]]:
    """All unordered pairs with at least one shared pixel."""
    ids = sorted(store)
    return [(first, second) for i, first in enumerate(ids)
            for second in ids[i + 1:]
            if mask_overlap_pixels(store, first, second) > 0]



def mask_touches_edge(store: dict, object_id: int, edge: str,
                      image_shape: tuple[int, int]) -> bool:
    """True when at least one occupied pixel touches an image border."""
    row, col, mask = store[object_id]
    height, width = image_shape
    bounds = {"top": row == 0, "bottom": row + mask.shape[0] == height,
              "left": col == 0, "right": col + mask.shape[1] == width}
    if edge not in bounds:
        raise ValueError("edge must be top, bottom, left, or right.")
    return bool(bounds[edge])



def mask_crosses_midline(store: dict, object_id: int, axis: str,
                         image_shape: tuple[int, int]) -> bool:
    """Occupied pixels must lie on both sides of the chosen center divider."""
    if axis not in ("vertical", "horizontal"):
        raise ValueError("axis must be vertical or horizontal.")
    first_side, second_side = (
        ((2, 3), (1, 4)) if axis == "vertical" else ((1, 2), (3, 4))
    )
    return (any(mask_quadrant_pixels(store, object_id, q, image_shape)
                for q in first_side) and
            any(mask_quadrant_pixels(store, object_id, q, image_shape)
                for q in second_side))



def mask_line_hit(store: dict, object_id: int, start: np.ndarray,
                  end: np.ndarray, image_shape: tuple[int, int]) -> bool:
    """Test a one-pixel Bresenham line between nearest (x,y) pixels (halves up)."""
    height, width = image_shape
    start_x, start_y = np.floor(start + 0.5).astype(int)
    end_x, end_y = np.floor(end + 0.5).astype(int)
    if not (0 <= start_x < width and 0 <= end_x < width and
            0 <= start_y < height and 0 <= end_y < height):
        raise ValueError("Line endpoints must lie within image bounds.")
    rr, cc = line(start_y, start_x, end_y, end_x)
    row, col, mask = store[object_id]
    inside = ((rr >= row) & (rr < row + mask.shape[0]) &
              (cc >= col) & (cc < col + mask.shape[1]))
    return bool(mask[rr[inside] - row, cc[inside] - col].any())



def union_mask(store: dict, ids, image_shape: tuple[int, int]) -> np.ndarray:
    """One full-size binary mask for the union of the supplied object IDs."""
    result = np.zeros(image_shape, dtype=bool)
    for object_id in ids:
        row, col, mask = store[int(object_id)]
        result[row:row + mask.shape[0], col:col + mask.shape[1]] |= mask
    return result



def mask_union_pixels(store: dict, ids, image_shape: tuple[int, int],
                      quadrant: int | None = None) -> int:
    """Count distinct covered pixels, not the sum of individual mask areas."""
    combined = union_mask(store, ids, image_shape)
    if quadrant is None:
        return int(np.count_nonzero(combined))
    top, bottom, left, right = _quadrant_bounds(quadrant, image_shape)
    return int(np.count_nonzero(combined[top:bottom, left:right]))



def mask_multiply_covered_pixels(store: dict, ids,
                                 image_shape: tuple[int, int], minimum: int = 2) -> int:
    """Count image pixels covered by at least `minimum` object masks."""
    coverage = np.zeros(image_shape, dtype=np.uint16)
    for object_id in ids:
        row, col, mask = store[int(object_id)]
        coverage[row:row + mask.shape[0], col:col + mask.shape[1]] += mask
    return int(np.count_nonzero(coverage >= minimum))



def mask_intersection_over_union(store: dict, first_id: int, second_id: int) -> float:
    """IoU of two distinct actual masks, including zero when they do not overlap."""
    shared = mask_overlap_pixels(store, first_id, second_id)
    area1 = int(np.count_nonzero(store[first_id][2]))
    area2 = int(np.count_nonzero(store[second_id][2]))
    return float(shared / (area1 + area2 - shared))



def object_ids_overlapping_mask(store: dict, anchor_id: int, candidate_ids) -> list[int]:
    """Sorted IDs of other candidate objects whose masks overlap the anchor."""
    return sorted(int(i) for i in candidate_ids if int(i) != anchor_id
                  and mask_overlap_pixels(store, int(i), anchor_id) > 0)




# =================================================================
# 6. Segmentation input preparation
# =================================================================



def load_mask_store(df: pd.DataFrame, directory: Path, prefix: str,
                    image_shape: tuple[int, int]) -> dict:
    """Load the scored SAM masks; key cropped masks by global object_id.

    The NPZ object order is identified by (object_class, label), where labels run
    from 1 to the number of masks for that object_class. The chosen mask is the
    highest-scoring candidate. Area and centroid are checked against the CSV.
    Each entry is (top_row, left_col, cropped_boolean_mask).
    """
    store = {}
    for object_class, group in df.groupby("object_class", sort=False):
        path = Path(directory) / f"{prefix}_{object_class}_masks.npz"
        labels = group["label"].to_numpy()
        if not np.array_equal(np.sort(labels), np.arange(1, len(group) + 1)):
            raise ValueError(f"{object_class}: labels must be unique integers 1..N.")

        with np.load(path) as archive:
            scores = archive["scores"]
            if scores.shape != (len(group), 3):
                raise ValueError(f"{path}: unexpected scores shape {scores.shape}.")
            best = scores.argmax(axis=1)
            for layer in np.unique(best):
                candidates = archive[f"masks_{layer + 1}"]
                if candidates.shape != (len(group), *image_shape):
                    raise ValueError(f"{path}: unexpected mask dimensions.")
                for obj in group.itertuples(index=False):
                    index = int(obj.label) - 1
                    if best[index] != layer:
                        continue
                    mask = candidates[index]
                    rows, cols = np.nonzero(mask)
                    if (len(rows) != obj.area or
                        not np.isclose(cols.mean(), obj.centroid_x, rtol=0, atol=1e-6) or
                        not np.isclose(rows.mean(), obj.centroid_y, rtol=0, atol=1e-6)):
                        raise ValueError(f"Mask does not match object_id {obj.object_id}.")
                    top, left = int(rows.min()), int(cols.min())
                    bottom, right = int(rows.max()) + 1, int(cols.max()) + 1
                    store[int(obj.object_id)] = (
                        top, left, mask[top:bottom, left:right].copy()
                    )
                del mask, candidates  # Release the full candidate layer.
    if len(store) != len(df):
        raise ValueError("Not every object has a corresponding mask.")
    return store



def save_selected_masks(store: dict, path: Path) -> None:
    """Write cropped selected masks to one compressed, pickle-free NPZ."""
    ids = sorted(store)
    arrays = {
        "object_ids": np.asarray(ids, dtype=np.int64),
        "top_rows": np.asarray([store[i][0] for i in ids], dtype=np.int64),
        "left_cols": np.asarray([store[i][1] for i in ids], dtype=np.int64),
    }
    arrays.update({f"mask_{i}": np.asarray(store[i][2], dtype=bool) for i in ids})
    np.savez_compressed(path, **arrays)




def validate_mask_features(df: pd.DataFrame, store: dict) -> None:
    """Check object IDs and, when supplied, area and centroid against selected masks."""
    if set(df["object_id"].astype(int)) != set(store):
        raise ValueError("Feature-table and mask IDs must correspond exactly.")
    for obj in df.itertuples(index=False):
        top, left, mask = store[int(obj.object_id)]
        rows, cols = np.nonzero(mask)
        if "area" in df and not np.isclose(len(rows), obj.area, rtol=0, atol=1e-6):
            raise ValueError(f"Object {obj.object_id}: mask area differs from feature table.")
        if "centroid_x" in df and not np.isclose(left + cols.mean(), obj.centroid_x, rtol=0, atol=1e-6):
            raise ValueError(f"Object {obj.object_id}: centroid_x differs from mask.")
        if "centroid_y" in df and not np.isclose(top + rows.mean(), obj.centroid_y, rtol=0, atol=1e-6):
            raise ValueError(f"Object {obj.object_id}: centroid_y differs from mask.")

def load_selected_masks(path: Path, image_shape: tuple[int, int],
                        expected_ids=None) -> dict[int, tuple[int, int, np.ndarray]]:
    """Load preselected cropped masks without knowing the segmentation algorithm.

    NPZ keys: object_ids, top_rows, left_cols and mask_<object_id> arrays.
    """
    store = {}
    with np.load(path, allow_pickle=False) as archive:
        ids = archive["object_ids"].tolist()
        tops = archive["top_rows"]
        lefts = archive["left_cols"]
        if len(ids) != len(set(ids)) or len(tops) != len(ids) or len(lefts) != len(ids):
            raise ValueError("Selected-mask IDs and offsets must align and be unique.")
        for i, top, left in zip(ids, tops, lefts):
            i, top, left = int(i), int(top), int(left)
            mask = archive[f"mask_{i}"]
            if mask.ndim != 2 or mask.dtype != bool or not mask.any():
                raise ValueError(f"Object {i}: selected mask must be a nonempty 2D boolean array.")
            if top < 0 or left < 0 or top + mask.shape[0] > image_shape[0] or left + mask.shape[1] > image_shape[1]:
                raise ValueError(f"Object {i}: mask extends outside the image.")
            store[i] = (top, left, mask)
    if expected_ids is not None and set(store) != set(map(int, expected_ids)):
        raise ValueError("Feature-table and selected-mask object IDs do not correspond.")
    return store
