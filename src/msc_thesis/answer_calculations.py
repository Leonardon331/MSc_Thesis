"""Reusable calculations for the QA benchmark.

This module only calculates answers from object-feature data. It does not
construct questions, sample randomly, mutate a benchmark, or depend on Jupyter.
The calculation functions accept requested feature names from the supplied data.
Spatial calculations still require the documented area and centroid columns.

The same functions can be imported by the notebook or other Python programs.
"""

### maybe make the functions for an aenet more modular or contained (what's better?)
### also the naming of some functions is very similar. mayb there should be more function distincness and flexibility for an agent


import numpy as np
import pandas as pd

# ===============================================================
# 1. Object selection, descriptive statistics and arithmetic
# ===============================================================

###_ are these actually usable by an agent?
def _require_numeric_feature(df: pd.DataFrame, feature: str | None) -> None:
    """Check that a requested feature exists and contains numeric values.

    The list of available numeric features comes from the provided DataFrame,
    not from a predefined list in this module. This is an internal helper.
    """
    if feature not in df.columns:
        raise ValueError(f"Feature {feature!r} is not a column in the data.")
    if not pd.api.types.is_numeric_dtype(df[feature]):
        raise ValueError(f"Feature {feature!r} must contain numeric values.")


def _filter_by_value(df: pd.DataFrame, column: str, value) -> pd.DataFrame:
    """Select rows matching a supplied value in an existing column.

    Unlike _filter_objects(), this also works with other categorical columns,
    such as 'cell_type' or 'region'. Any matching value can be provided.
    """
    if column not in df.columns:
        raise ValueError(f"Column {column!r} is not present in the data.")
    return df[df[column] == value]


def filter_objects(df: pd.DataFrame, object_class: str | None = None) -> pd.DataFrame:
    """Select objects belonging to one object_class type.

    Parameters
    ----------
    df : DataFrame
        Object records containing an 'object_class' column.
    object_class : str or None
        Name of the desired object_class; None selects all objects.

    Returns
    -------
    DataFrame
        The selected rows. No data is modified.
    """
    return df if object_class is None else _filter_by_value(df, "object_class", object_class)


def get_object(df: pd.DataFrame, object_id: int) -> pd.Series:
    """Get the record for a specific object ID.

    Parameters
    ----------
    df : DataFrame
        Object records with unique 'object_id' values.
    object_id : int
        ID to retrieve.

    Returns
    -------
    Series
        The matching row.

    Raises
    ------
    ValueError
        If the requested ID is absent.
    """
    matches = df[df["object_id"] == object_id]
    if matches.empty:
        raise ValueError(f"Object ID {object_id} is unavailable.")
    return matches.iloc[0]


def find_first_matching_id(df: pd.DataFrame, feature: str, comparison: str, value) -> int:
    """Find the lowest ID satisfying a feature comparison.

    Parameters
    ----------
    df : DataFrame
        Object records with 'object_id' and the requested feature.
    feature : str
        Column to compare.
    comparison : str
        One of '<', '>' or '=='.
    value : scalar
        Comparison value (a number or category as appropriate).

    Returns
    -------
    int
        Smallest matching object ID, or 0 when no row matches.

    Raises
    ------
    ValueError
        If the comparison operator is unsupported.
    """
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
    """Select an object ranked by a feature, breaking ties by ID.

    Parameters
    ----------
    df : DataFrame
        Candidate objects with 'object_id' and the requested feature.
    feature : str
        Existing numeric column to rank.
    extreme : str
        'smallest' for ascending or 'largest' for descending feature values.
    rank : int
        One-based rank, e.g. 2 means second-largest or second-smallest.

    Returns
    -------
    Series
        The selected object's record.

    Notes
    -----
    Equal feature values are always ordered by ascending 'object_id'.
    """
    if df.empty or rank < 1 or rank > len(df) or extreme not in ("smallest", "largest"):
        raise ValueError("No object available for the requested rank or extreme.")
    _require_numeric_feature(df, feature)
    ordered = df.sort_values(
        [feature, "object_id"], ascending=[extreme == "smallest", True]
    )
    return ordered.iloc[rank - 1]


def calculate_aggregation(df: pd.DataFrame, method: str, feature: str | None = None) -> int | float:
    """Aggregate a numeric feature, or count objects.

    Parameters
    ----------
    df : DataFrame
        Objects included in the calculation (already filtered if needed).
    method : str
        'count', 'total', 'average', 'median', 'lower quartile (linear
        interpolation)', 'upper quartile (linear interpolation)',
        'sample standard deviation', or 'sample variance'.
    feature : str or None
        Any existing numeric column, such as 'area' or 'perimeter'.
        Omit it when method is 'count'.

    Returns
    -------
    int or float
        Object count or numeric statistic.

    Notes
    -----
    Quartiles use linear interpolation. Sample variance and sample standard
    deviation use ddof=1, so at least two values are required.
    """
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


def calculate_correlation(df: pd.DataFrame, method: str,
                          feature1: str, feature2: str) -> float:
    """Calculate Pearson or Spearman correlation between two numeric features.

    Parameters
    ----------
    df : DataFrame
        Objects containing both numeric columns.
    method : str
        'pearson' for linear correlation or 'spearman' for ranks.
    feature1, feature2 : str
        Existing numeric columns to correlate.

    Returns
    -------
    float
        Correlation coefficient.

    Raises
    ------
    ValueError
        Fewer than two observations, unsupported method, or undefined result.
    """
    if method not in ("pearson", "spearman") or len(df) < 2:
        raise ValueError("Correlation requires at least two observations.")
    _require_numeric_feature(df, feature1)
    _require_numeric_feature(df, feature2)
    answer = df[feature1].corr(df[feature2], method=method)
    if not np.isfinite(answer):
        raise ValueError("Correlation is undefined for this group.")
    return float(answer)


def calculate_arithmetic(value1: float, value2: float, operation: str) -> float:
    """Apply one arithmetic operation to two numeric values.

    Parameters
    ----------
    value1, value2 : float
        Operands in the order given by the question.
    operation : str
        'sum', 'absolute difference', 'product', or 'quotient'.

    Returns
    -------
    float
        Calculated result. Difference is absolute; quotient is value1/value2.

    Raises
    ------
    ValueError
        Unsupported operation or division by zero.
    """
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

# ===============================================================
# 2. Quadrants and distances between object centroids
# ===============================================================

def get_quadrant_objects(df: pd.DataFrame, quadrant: int | None,
                         image_shape: tuple[int, int]) -> pd.DataFrame:
    """Select objects by centroid quadrant, not circle coverage.

    Parameters
    ----------
    df : DataFrame
        Objects with 'centroid_x' and 'centroid_y'.
    quadrant : int or None
        1 top-right; 2 top-left; 3 bottom-left; 4 bottom-right.
        None selects the whole image.
    image_shape : tuple[int, int]
        (height, width) of the image in pixels.

    Returns
    -------
    DataFrame
        Objects whose centroids fall in the selected quadrant.

    Notes
    -----
    A centroid on the horizontal/vertical center line belongs to the
    bottom/right half, respectively.
    """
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

###### a bit double, also check function names
def select_objects(df: pd.DataFrame, object_class: str | None, quadrant: int | None,
                   image_shape: tuple[int, int]) -> pd.DataFrame:
    """Combine object_class and centroid-quadrant restrictions.

    Parameters
    ----------
    df : DataFrame
        Source object table.
    object_class : str or None
        Required object_class, or None for all types.
    quadrant : int or None
        Quadrant number 1–4, or None for the entire image.
    image_shape : tuple[int, int]
        (height, width) of the image.

    Returns
    -------
    DataFrame
        Rows satisfying both optional conditions.
    """
    return filter_objects(get_quadrant_objects(df, quadrant, image_shape), object_class)

#### a bit dependent
def centroid(obj: pd.Series) -> np.ndarray:
    """Return the (x, y) coordinates of one object as a NumPy array.

    Parameters
    ----------
    obj : Series
        One object containing 'centroid_x' and 'centroid_y'.

    Returns
    -------
    ndarray
        Array [x, y] of floating-point coordinates.
    """
    return np.array([obj["centroid_x"], obj["centroid_y"]], dtype=float)


def euclidean_distance(point1: np.ndarray, point2: np.ndarray) -> float:
    """Calculate the straight-line distance between two points.

    Parameters
    ----------
    point1, point2 : ndarray
        Equal-length coordinate arrays, normally [x, y].

    Returns
    -------
    float
        Euclidean (L2) distance between the points.
    """
    return float(np.linalg.norm(point1 - point2))


def pairwise_distances(df: pd.DataFrame) -> np.ndarray:
    """Calculate each unordered pairwise centroid distance once.

    Parameters
    ----------
    df : DataFrame
        Objects with centroid coordinates, at least two rows.

    Returns
    -------
    ndarray
        Distances for pairs with indices i < j (no self- or reversed pairs).
    """
    points = df[["centroid_x", "centroid_y"]].to_numpy()
    if len(points) < 2:
        raise ValueError("At least two objects are needed.")
    i, j = np.triu_indices(len(points), k=1)
    return np.linalg.norm(points[i] - points[j], axis=1)


def summarize_distances(df: pd.DataFrame, method: str) -> float:
    """Summarize all unordered pairwise centroid distances.

    Parameters
    ----------
    df : DataFrame
        Objects included in the pairwise calculation.
    method : str
        'minimum', 'maximum', 'average', 'median', 'sample variance',
        or 'sample standard deviation'.

    Returns
    -------
    float
        Requested statistic. Sample statistics use ddof=1.

    Raises
    ------
    ValueError
        When too few objects or pairs are available for the statistic.
    """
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
    """Select closest or farthest distinct objects from two groups.

    Parameters
    ----------
    first, second : DataFrame
        Object sets with IDs and centroid coordinates. The same group can be
        supplied twice to find a pair *within* that group.
    extreme : str
        'minimum' for closest or 'maximum' for farthest.

    Returns
    -------
    tuple[Series, Series]
        The selected first and second object records.

    Notes
    -----
    Object IDs are sorted before comparisons. Equal distances are resolved
    by the lowest first ID, followed by the lowest second ID. Same-group
    comparisons use only i < j; self-pairs are always excluded.
    """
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

# ===============================================================
# 3. Circle geometry, overlap, and line-segment intersections
# ===============================================================

def circle_radii(df: pd.DataFrame) -> np.ndarray:
    """Model every object as a circle and calculate its radius.

    Parameters
    ----------
    df : DataFrame
        Objects whose 'area' values represent circle areas.

    Returns
    -------
    ndarray
        Radius for each object, sqrt(area / pi), in input row order.
    """
    return np.sqrt(df["area"].to_numpy() / np.pi)


def circle_quadrant_position(df: pd.DataFrame, quadrant: int,
                             image_shape: tuple[int, int]) -> tuple[np.ndarray, np.ndarray]:
    """Check whether modeled circles are fully inside or intersect a quadrant.

    Parameters
    ----------
    df : DataFrame
        Circles represented by area and centroid coordinates.
    quadrant : int
        Quadrant number 1–4.
    image_shape : tuple[int, int]
        Image (height, width).

    Returns
    -------
    tuple[ndarray, ndarray]
        Two Boolean masks: (fully inside, intersects).

    Notes
    -----
    The closest point of the quadrant rectangle to the circle center is
    used for the intersection test. Mere external tangency is excluded.
    A circle entirely inside the quadrant is also counted as intersecting.
    """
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
    """Identify circles that overlap another circle in the supplied scope.

    Parameters
    ----------
    df : DataFrame
        Circles represented by their area and centroid coordinates.
        Only circles present in this DataFrame are compared.

    Returns
    -------
    ndarray
        Boolean mask: True if an object's circle overlaps another.

    Notes
    -----
    Overlap requires center distance < sum of radii. Tangency does not
    count, and a circle is never tested against itself.
    """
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
    """Find circles strictly intersected by a finite line segment.

    Parameters
    ----------
    df : DataFrame
        Candidate circles represented by area and centroid coordinates.
    start, end : ndarray
        Distinct endpoint coordinates [x, y].

    Returns
    -------
    DataFrame
        Objects whose modeled circles intersect the finite segment.

    Notes
    -----
    Let A=start, B=end and P=circle center. Project P onto A+t(B-A),
    where t=((P-A) dot (B-A))/||B-A||². Clamp t to [0,1] to find the closest
    point on the line segment. Intersect only if this point's distance to P
    is strictly less than the radius; tangency is excluded.
    """
    vector = end - start
    length_squared = float(np.dot(vector, vector))
    if length_squared == 0:
        raise ValueError("A line segment needs different endpoint coordinates.")
    points = df[["centroid_x", "centroid_y"]].to_numpy()
    t = np.sum((points - start) * vector, axis=1) / length_squared
    closest = start + np.clip(t, 0, 1)[:, None] * vector
    distance = np.linalg.norm(points - closest, axis=1)
    return df[distance < circle_radii(df)]  # Tangency is explicitly excluded.
