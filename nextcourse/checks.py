"""Sanity-check reporting used after each pipeline stage."""

import pandas as pd


def run_checks(checks, title):
    """Print a table of named checks and stop on the first failure.

    Parameters
    ----------
    checks : list of tuple
        Each item is ``(name, observed, passed)`` where ``observed`` is
        the value shown in the table and ``passed`` is a bool.
    title : str
        Heading printed above the table.

    Returns
    -------
    pandas.DataFrame
        One row per check with columns ``check``, ``observed`` and
        ``status``.

    Raises
    ------
    AssertionError
        If any check failed; the message lists the failed names.
    """
    table = pd.DataFrame(checks, columns=["check", "observed", "passed"])
    table["status"] = table["passed"].map({True: "pass", False: "FAIL"})
    table = table.drop(columns="passed")
    print(title)
    print(table.to_string(index=False))
    failed = table.loc[table["status"] == "FAIL", "check"].tolist()
    if failed:
        raise AssertionError("failed checks: " + "; ".join(failed))
    return table
