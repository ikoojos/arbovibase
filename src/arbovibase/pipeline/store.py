"""Vintage store (AD8): counts as they were known on each date.

The store keeps the reporting triangle (municipality x onset week x reporting lags), from which the value
of any week as known at any later date can be rebuilt. Years without an entry date get estimated vintages
(notification week plus the state's notification-to-entry gap), as in the AutoML protocol v1.1.
"""
from pathlib import Path

import numpy as np
import pandas as pd

from ..research.automl_lib import MAX_LAG, build_cube, gap_distribution


def load_triangle(disease, store_dir):
    d = Path(store_dir) / disease
    tri = pd.read_parquet(d / 'triangle.parquet')
    gap = pd.read_parquet(d / 'gap.parquet') if (d / 'gap.parquet').exists() else None
    return tri, gap


def cube(disease, store_dir, start=None, end=None):
    """V[m, w, l]: count for onset week w as known l weeks later (l = 26: final)."""
    tri, gap = load_triangle(disease, store_dir)
    start = pd.Timestamp(start) if start else tri.onset_week.min()
    end = pd.Timestamp(end) if end else tri.onset_week.max()
    start = start - pd.Timedelta(days=(start.weekday() + 1) % 7)
    gap_p = gap_distribution(gap, sorted(gap.year.unique())) if gap is not None and (tri.dig_lag < 0).any() else None
    V, weeks, muns = build_cube(tri, start, end, gap_p)
    return V, weeks, muns


def known_at(V, t):
    """Matrix (municipalities x weeks 0..t) of counts as known at the end of week t."""
    w = np.arange(t + 1)
    return np.maximum(V[:, w, np.clip(t - w, 0, MAX_LAG)], 0)
