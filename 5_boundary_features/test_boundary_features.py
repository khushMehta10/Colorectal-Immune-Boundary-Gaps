"""Synthetic checks of the run-length arithmetic and a simple geometry case (run with pytest)."""

import numpy as np
import pandas as pd
from shapely.geometry import LineString, box

from boundary_features import calculate, runs


def test_runs():
    flags = np.array([1, 1, 0, 0, 0, 1, 1, 0, 1, 1], dtype=bool)
    assert runs(flags, np.full(10, 20)) == (2, 60, 4)


def test_geometry_smoke():
    lines = [LineString([(0, 0), (200, 0)])]
    stroma = [box(-20, 0, 220, 60)]
    cells = pd.DataFrame({"x_um": [10, 30, 50, 150, 170, 190], "y_um": [10] * 6})
    summary, detail = calculate(lines, stroma, cells, threshold=1000)
    assert summary["evaluable_boundary_um"] == 200
    assert len(detail) == 10
    assert summary["total_assigned_lymphocytes"] == 6
    assert 0 <= summary["coverage_percent"] <= 100
