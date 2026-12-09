"""Small LAPJV-compatible adapter for restricted/offline installations.

Ultralytics uses only ``lap.lapjv``. SciPy's optimized linear assignment gives
the same assignment contract needed by ByteTrack and BoT-SORT, including
rectangular matrices and a maximum accepted cost.
"""

import numpy as np
from scipy.optimize import linear_sum_assignment

__version__ = "0.5.12-scipy-adapter"


def lapjv(cost_matrix, extend_cost=True, cost_limit=np.inf, return_cost=True):
    del extend_cost  # SciPy natively supports rectangular matrices.
    costs = np.asarray(cost_matrix)
    row_count, column_count = costs.shape
    row_assignment = np.full(row_count, -1, dtype=np.int32)
    column_assignment = np.full(column_count, -1, dtype=np.int32)
    rows, columns = linear_sum_assignment(costs)
    total_cost = 0.0
    for row, column in zip(rows, columns):
        value = float(costs[row, column])
        if value <= cost_limit:
            row_assignment[row] = column
            column_assignment[column] = row
            total_cost += value
    if return_cost:
        return total_cost, row_assignment, column_assignment
    return row_assignment, column_assignment
