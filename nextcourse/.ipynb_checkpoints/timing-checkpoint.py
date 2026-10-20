"""Wall-clock time of every notebook code cell.

:class:`CellTimer` registers on IPython's ``pre_run_cell`` and
``post_run_cell`` events, so no cell needs timing code of its own.
Each cell is labeled by its first comment line, which every code cell
in the notebook starts with.
"""

import time

import pandas as pd


class CellTimer:
    """Record the duration of each executed cell.

    Attributes
    ----------
    records : list of dict
        One entry per finished cell with ``stage`` and ``seconds``.
    """

    def __init__(self):
        self.records = []
        self._start = None
        self._label = None

    def register(self, shell):
        """Attach the timer to an IPython shell; returns ``self``."""
        shell.events.register("pre_run_cell", self._before)
        shell.events.register("post_run_cell", self._after)
        return self

    def _before(self, info):
        """Remember the start time and the label of the cell."""
        first = info.raw_cell.strip().splitlines()[0] if info.raw_cell else ""
        self._label = first.lstrip("# ").strip() or "(unlabeled)"
        self._start = time.perf_counter()

    def _after(self, result):
        """Store the elapsed time of the cell that just finished."""
        if self._start is None:
            return
        self.records.append({
            "stage": self._label,
            "seconds": time.perf_counter() - self._start,
        })
        self._start = None

    def table(self):
        """Durations as a table with each cell's share of the total."""
        frame = pd.DataFrame(self.records)
        frame["share"] = frame["seconds"] / frame["seconds"].sum()
        return frame
