"""Frequent itemsets, association rules and sequential patterns.

FP-Growth and PrefixSpan come from Spark MLlib. Spark converts a
fractional support into a minimum count by rounding the product of
the fraction and the number of transactions up to the next integer.
To make that count equal ``min_count`` without floating-point error,
the fraction passed to Spark is ``(min_count - 0.5) / n``.
"""

import math

import fim
import numpy as np
import pandas as pd
from pyspark.ml.fpm import FPGrowth, PrefixSpan
from pyspark.sql import functions as F
from scipy.stats import hypergeom


def _fraction(min_count, n_rows):
    """Support fraction whose rounded-up count equals ``min_count``."""
    return (min_count - 0.5) / n_rows


def make_baskets(train):
    """Collect each learner's training courses into one transaction.

    Parameters
    ----------
    train : pyspark.sql.DataFrame
        Training reviews with ``reviewers`` and ``course_id``.

    Returns
    -------
    pyspark.sql.DataFrame
        Columns ``reviewers`` and ``items`` (array of course ids).
    """
    return train.groupBy("reviewers").agg(
        F.collect_set("course_id").alias("items")
    )


def mine_itemsets(baskets, min_count, min_conf):
    """Fit Spark's parallel FP-Growth on the baskets.

    Parameters
    ----------
    baskets : pyspark.sql.DataFrame
        Output of :func:`make_baskets`.
    min_count : int
        Absolute support threshold.
    min_conf : float
        Lowest rule confidence to generate.

    Returns
    -------
    tuple
        ``(model, n_baskets)`` where ``model`` is the fitted
        ``FPGrowthModel``.
    """
    n_baskets = baskets.count()
    model = FPGrowth(
        itemsCol="items",
        minSupport=_fraction(min_count, n_baskets),
        minConfidence=min_conf,
    ).fit(baskets)
    return model, n_baskets


def itemsets_frame(model):
    """Return frequent itemsets as a pandas table.

    Returns
    -------
    pandas.DataFrame
        Columns ``items`` (sorted tuple), ``count`` and ``size``.
    """
    table = model.freqItemsets.toPandas()
    table["items"] = table["items"].map(lambda row: tuple(sorted(row)))
    table = table.rename(columns={"freq": "count"})
    table["size"] = table["items"].map(len)
    return table.sort_values(["size", "count"], ascending=[True, False])


def pyfim_itemsets(transactions, min_count):
    """Mine the same itemsets with PyFIM for cross-checking Spark.

    Parameters
    ----------
    transactions : list of list
        One list of course ids per learner.
    min_count : int
        Absolute support threshold (passed to PyFIM as a negative
        number, its convention for absolute support).

    Returns
    -------
    dict
        Maps a sorted tuple of course ids to its support count.
    """
    found = fim.fpgrowth(transactions, supp=-min_count, zmin=1)
    return {tuple(sorted(items)): count for items, count in found}


def rules_frame(model, itemsets, n_baskets, catalog):
    """Label Spark's association rules and recompute their measures.

    Confidence and lift are recomputed from itemset counts so the
    notebook can check them against Spark's values. A rule is
    ``cross`` when its courses come from more than one institution.

    Parameters
    ----------
    model : FPGrowthModel
    itemsets : pandas.DataFrame
        Output of :func:`itemsets_frame`.
    n_baskets : int
    catalog : pandas.DataFrame
        Course table with ``course_id``, ``name`` and ``institution``.

    Returns
    -------
    pandas.DataFrame
        One row per rule with Spark's measures, the recomputed
        measures, institution scope and readable names.
    """
    counts = dict(zip(itemsets["items"], itemsets["count"]))
    names = dict(zip(catalog["course_id"], catalog["name"]))
    owner = dict(zip(catalog["course_id"], catalog["institution"]))
    rules = model.associationRules.toPandas()
    rules["antecedent"] = rules["antecedent"].map(
        lambda row: tuple(sorted(row))
    )
    rules["consequent"] = rules["consequent"].map(lambda row: row[0])
    whole = [
        tuple(sorted(ante + (cons,)))
        for ante, cons in zip(rules["antecedent"], rules["consequent"])
    ]
    rules["n_rule"] = [counts[items] for items in whole]
    rules["n_ante"] = [counts[ante] for ante in rules["antecedent"]]
    rules["n_cons"] = rules["consequent"].map(
        lambda course: counts[(course,)]
    )
    rules["conf_check"] = rules["n_rule"] / rules["n_ante"]
    rules["lift_check"] = (
        rules["conf_check"] * n_baskets / rules["n_cons"]
    )
    rules["lift_bound"] = n_baskets / rules[["n_ante", "n_cons"]].max(1)
    institutions = [
        {owner.get(course) for course in items} for items in whole
    ]
    rules["scope"] = [
        "cross" if len(group) > 1 else "within" for group in institutions
    ]
    rules["if_courses"] = rules["antecedent"].map(
        lambda row: " + ".join(names.get(course, course) for course in row)
    )
    rules["then_course"] = rules["consequent"].map(
        lambda course: names.get(course, course)
    )
    rules["size"] = [len(items) for items in whole]
    return rules


def rule_list(model):
    """Antecedent, consequent and confidence of every mined rule.

    This is the light form of the rules that the rule recommender
    needs; :func:`rules_frame` adds counts, checks and names for the
    rules reported in the notebook.

    Parameters
    ----------
    model : FPGrowthModel

    Returns
    -------
    pandas.DataFrame
        Columns ``antecedent`` (sorted tuple), ``consequent`` and
        ``confidence``.
    """
    rules = model.associationRules.select(
        "antecedent", "consequent", "confidence"
    ).toPandas()
    rules["antecedent"] = rules["antecedent"].map(
        lambda row: tuple(sorted(row))
    )
    rules["consequent"] = rules["consequent"].map(lambda row: row[0])
    return rules


def make_sequences(train):
    """Order each learner's training courses by review date.

    Courses reviewed on the same day form one element (an itemset),
    following the sequence definition used by PrefixSpan.

    Returns
    -------
    pyspark.sql.DataFrame
        Columns ``reviewers`` and ``sequence`` (array of arrays).
    """
    daily = train.groupBy("reviewers", "date").agg(
        F.sort_array(F.collect_set("course_id")).alias("element")
    )
    steps = daily.groupBy("reviewers").agg(
        F.sort_array(F.collect_list(F.struct("date", "element"))).alias(
            "steps"
        )
    )
    return steps.select(
        "reviewers", F.col("steps.element").alias("sequence")
    )


def mine_sequences(sequences, min_count, max_len):
    """Run Spark's PrefixSpan on the date-ordered sequences.

    Returns
    -------
    pandas.DataFrame
        Columns ``sequence`` (tuple of tuples), ``count`` and
        ``length`` (number of courses in the pattern).
    """
    n_rows = sequences.count()
    patterns = (
        PrefixSpan(
            minSupport=_fraction(min_count, n_rows),
            maxPatternLength=max_len,
        )
        .findFrequentSequentialPatterns(sequences)
        .toPandas()
    )
    patterns["sequence"] = patterns["sequence"].map(
        lambda row: tuple(tuple(element) for element in row)
    )
    patterns = patterns.rename(columns={"freq": "count"})
    patterns["length"] = patterns["sequence"].map(
        lambda row: sum(len(element) for element in row)
    )
    return patterns


def pair_orders(train, pairs):
    """Count exact review orders for given course pairs.

    PrefixSpan only returns orders that clear the support threshold,
    so a pair whose reverse order is rare would look one-sided. This
    function counts all three outcomes directly for every pair.

    Parameters
    ----------
    train : pyspark.sql.DataFrame
        Training reviews with ``date``.
    pairs : pandas.DataFrame
        Columns ``first`` and ``second`` with ``first < second``.

    Returns
    -------
    pandas.DataFrame
        For each pair: ``n_forward`` (first reviewed earlier),
        ``n_backward`` (second reviewed earlier) and ``n_same``
        (same day).
    """
    spark = train.sparkSession
    wanted = spark.createDataFrame(pairs[["first", "second"]])
    left = train.select(
        "reviewers", F.col("course_id").alias("first"),
        F.col("date").alias("d1"),
    )
    right = train.select(
        "reviewers", F.col("course_id").alias("second"),
        F.col("date").alias("d2"),
    )
    joined = (
        left.join(right, "reviewers")
        .filter(F.col("first") < F.col("second"))
        .join(F.broadcast(wanted), ["first", "second"])
    )
    outcome = (
        F.when(F.col("d1") < F.col("d2"), "n_forward")
        .when(F.col("d1") > F.col("d2"), "n_backward")
        .otherwise("n_same")
    )
    table = (
        joined.withColumn("outcome", outcome)
        .groupBy("first", "second")
        .pivot("outcome", ["n_forward", "n_backward", "n_same"])
        .count()
        .fillna(0)
        .toPandas()
    )
    return pairs.merge(table, on=["first", "second"], how="left").fillna(0)


def sequence_counts(patterns):
    """Map two-step patterns ``(a, b)`` to their PrefixSpan counts."""
    two_step = patterns[
        (patterns["length"] == 2) & (patterns["sequence"].map(len) == 2)
    ]
    return {
        (row[0][0], row[1][0]): count
        for row, count in zip(two_step["sequence"], two_step["count"])
    }


def rule_keys(table, scope=None):
    """Set of ``(antecedent, consequent)`` pairs, optionally by scope."""
    if scope is not None:
        table = table[table["scope"] == scope]
    return set(zip(table["antecedent"], table["consequent"]))


def rules_from_itemsets(counts, min_conf):
    """Single-consequent rules generated from itemset counts.

    For every frequent itemset ``S`` with two or more courses and each
    course ``c`` in it, the rule ``S - {c} -> c`` is kept when its
    confidence ``n(S) / n(S - {c})`` reaches ``min_conf``. Every
    subset of a frequent itemset is frequent, so all the counts the
    confidence needs are in ``counts``. This reproduces the rules
    Spark's FP-Growth returns and is used on subsamples mined with
    PyFIM.

    Parameters
    ----------
    counts : dict
        Sorted tuple of course ids to support count.
    min_conf : float

    Returns
    -------
    dict
        ``(antecedent, consequent)`` to confidence.
    """
    rules = {}
    for items, count in counts.items():
        if len(items) < 2:
            continue
        for course in items:
            antecedent = tuple(item for item in items if item != course)
            confidence = count / counts[antecedent]
            if confidence >= min_conf:
                rules[(antecedent, course)] = confidence
    return rules


def search_space_size(n_items, max_size):
    """Number of single-consequent rules over ``n_items`` courses.

    An itemset of ``size`` courses yields ``size`` rules, so the count
    is the sum of ``size * C(n_items, size)`` for sizes 2 to
    ``max_size``. It is the number of hypothesis tests a Bonferroni
    correction must account for when any rule up to that size could
    have been reported.
    """
    return sum(size * math.comb(n_items, size)
               for size in range(2, max_size + 1))


def rule_significance(rules, counts, n_baskets):
    """One-sided Fisher exact p-values of each rule.

    A rule ``A -> c`` is compared with ``{} -> c`` (association) and,
    when ``A`` has more than one course, also with every rule
    ``A - {z} -> c`` (productivity). Within the learners who hold the
    smaller antecedent, each test asks whether the extra courses raise
    the chance of ``c``; the p-value is the upper tail of the
    hypergeometric distribution. The productive p-value is the largest
    over all parents, so a rule is productive only when each of its
    courses adds evidence.

    Parameters
    ----------
    rules : pandas.DataFrame
        Columns ``antecedent`` (sorted tuple) and ``consequent``.
    counts : dict
        Sorted tuple of course ids to support count.
    n_baskets : int

    Returns
    -------
    pandas.DataFrame
        Columns ``p_association`` and ``p_productive`` in row order.
    """
    association = np.empty(len(rules))
    productive = np.empty(len(rules))
    for row, (ante, cons) in enumerate(
            zip(rules["antecedent"], rules["consequent"])):
        whole = counts[tuple(sorted(ante + (cons,)))]
        drawn = counts[ante]
        parents = [()] + [
            tuple(item for item in ante if item != dropped)
            for dropped in ante if len(ante) > 1
        ]
        values = []
        for parent in parents:
            if parent:
                population = counts[parent]
                hits = counts[tuple(sorted(parent + (cons,)))]
            else:
                population, hits = n_baskets, counts[(cons,)]
            # Chance of at least `whole` reviewers of the consequent
            values.append(hypergeom.sf(whole - 1, population, hits, drawn))
        association[row] = values[0]
        productive[row] = max(values)
    return pd.DataFrame({"p_association": association,
                         "p_productive": productive}, index=rules.index)


def stability(transactions, min_count, min_conf, n_subsamples, seed):
    """Selection frequency of each rule over random half-samples.

    Each draw keeps ``floor(n / 2)`` learners chosen without
    replacement, mines it with PyFIM at the support count scaled to
    the half-sample, and generates rules with
    :func:`rules_from_itemsets`. A rule's selection frequency is the
    share of draws in which it appears.

    Parameters
    ----------
    transactions : list of list
        One list of course ids per learner.
    min_count : int
        Support count on the full data; each half-sample uses
        ``ceil(min_count * half / n)``.
    min_conf : float
    n_subsamples : int
    seed : int

    Returns
    -------
    tuple
        ``(frequency, half_count)``: a dict from
        ``(antecedent, consequent)`` to selection frequency and the
        support count used on each half-sample.
    """
    rng = np.random.default_rng(seed)
    size = len(transactions) // 2
    half_count = math.ceil(min_count * size / len(transactions))
    tally = {}
    for _ in range(n_subsamples):
        chosen = rng.choice(len(transactions), size=size, replace=False)
        sample = [transactions[index] for index in chosen]
        counts = pyfim_itemsets(sample, half_count)
        for key in rules_from_itemsets(counts, min_conf):
            tally[key] = tally.get(key, 0) + 1
    frequency = {key: hits / n_subsamples for key, hits in tally.items()}
    return frequency, half_count
