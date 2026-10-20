"""Sanity-check reporting and tidy value tables for the notebook."""

import math
import numbers

import pandas as pd


def format_value(value):
    """Format one table value for display.

    Whole numbers, including whole-valued floats such as counts that
    pandas stored as floats, get thousands separators and no decimals;
    other numbers get four decimals; a missing number (NaN) is shown
    as an empty cell; anything else is shown as text.

    Parameters
    ----------
    value : object

    Returns
    -------
    str
    """
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, numbers.Integral):
        return f"{value:,}"
    if isinstance(value, numbers.Real):
        if math.isnan(value):
            return ""
        if float(value).is_integer():
            return f"{int(value):,}"
        return f"{value:.4f}"
    return str(value)


def tidy(values, name="value"):
    """Table of mixed counts and shares with each value formatted.

    Parameters
    ----------
    values : dict, pandas.Series or pandas.DataFrame
        A mapping or Series becomes a one-column table named
        ``name``; a DataFrame keeps its shape.
    name : str
        Column name for a mapping or Series.

    Returns
    -------
    pandas.DataFrame
        The same values as formatted strings.
    """
    if isinstance(values, pd.DataFrame):
        table = values
    else:
        table = pd.Series(values, dtype=object).to_frame(name)
    return table.apply(lambda column: column.map(format_value))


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
    table["observed"] = table["observed"].map(format_value)
    table["status"] = table["passed"].map({True: "pass", False: "FAIL"})
    table = table.drop(columns="passed")
    print(title)
    print(table.to_string(index=False))
    failed = table.loc[table["status"] == "FAIL", "check"].tolist()
    if failed:
        raise AssertionError("failed checks: " + "; ".join(failed))
    return table
