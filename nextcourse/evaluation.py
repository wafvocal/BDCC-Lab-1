"""Ranking metrics, uncertainty estimates and paired tests.

Each learner contributes exactly one held-out course, so hit rate and
NDCG are computed per learner and then averaged. Keeping the
per-learner values makes the bootstrap and the paired tests possible.
"""

import numpy as np
import pandas as pd


def target_columns(inter, targets):
    """Column position of each learner's held-out course.

    Parameters
    ----------
    inter : Interactions
    targets : pandas.Series
        Held-out course id indexed by learner name.

    Returns
    -------
    numpy.ndarray
        One position per row of ``inter``; ``-1`` when the course
        never appears in training and so cannot be recommended.
    """
    aligned = targets.reindex(inter.users)
    return inter.item_index.get_indexer(aligned.to_numpy())


def hit_positions(recs, target_cols, valid=None):
    """Rank position (0-based) of the target in each list, or -1.

    Parameters
    ----------
    recs : numpy.ndarray
        ``(n_users, k)`` course positions from ``top_k``.
    target_cols : numpy.ndarray
        Output of :func:`target_columns`.
    valid : numpy.ndarray, optional
        Boolean ``(n_users, k)`` mask; positions marked ``False``
        (for example, popularity fill) do not count as hits.
    """
    match = recs == target_cols[:, None]
    if valid is not None:
        match &= valid
    found = match.any(axis=1)
    return np.where(found, match.argmax(axis=1), -1)


def per_user_metrics(positions):
    """Hit (0 or 1) and NDCG for each learner.

    With one relevant course, the ideal DCG is 1, so NDCG reduces to
    ``1 / log2(position + 2)`` for a hit at 0-based ``position`` and
    0 for a miss.
    """
    found = positions >= 0
    hit = found.astype(np.float64)
    ndcg = np.zeros(len(positions))
    ndcg[found] = 1.0 / np.log2(positions[found] + 2.0)
    return hit, ndcg


def bootstrap_interval(values, n_boot, seed, level=0.95):
    """Percentile bootstrap interval for a mean over learners.

    Returns
    -------
    tuple of float
        ``(low, high)``.
    """
    rng = np.random.default_rng(seed)
    size = len(values)
    means = np.empty(n_boot)
    for draw in range(n_boot):
        means[draw] = values[rng.integers(0, size, size)].mean()
    tail = (1.0 - level) / 2.0 * 100.0
    low, high = np.percentile(means, [tail, 100.0 - tail])
    return low, high


def paired_permutation(first, second, n_perm, seed, chunk=250):
    """Two-sided paired randomization test on per-learner scores.

    Under the null hypothesis the two models are exchangeable for
    each learner, so the sign of each paired difference is flipped at
    random. The p-value includes the observed arrangement.

    Returns
    -------
    tuple of float
        ``(mean_difference, p_value)``.
    """
    diff = first - second
    observed = abs(diff.mean())
    rng = np.random.default_rng(seed)
    extreme = 0
    for start in range(0, n_perm, chunk):
        size = min(chunk, n_perm - start)
        signs = rng.choice((-1.0, 1.0), size=(size, len(diff)))
        extreme += int((np.abs(signs @ diff / len(diff)) >= observed).sum())
    return diff.mean(), (extreme + 1) / (n_perm + 1)


def summarize(per_user, n_boot, seed):
    """Table of hit rate and NDCG with bootstrap intervals.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays.

    Returns
    -------
    pandas.DataFrame
        Indexed by model, sorted by hit rate.
    """
    rows = []
    for name, (hit, ndcg) in per_user.items():
        hit_low, hit_high = bootstrap_interval(hit, n_boot, seed)
        ndcg_low, ndcg_high = bootstrap_interval(ndcg, n_boot, seed)
        rows.append(
            {"model": name, "hit_rate": hit.mean(), "hr_low": hit_low,
             "hr_high": hit_high, "ndcg": ndcg.mean(),
             "ndcg_low": ndcg_low, "ndcg_high": ndcg_high}
        )
    table = pd.DataFrame(rows).set_index("model")
    return table.sort_values("hit_rate", ascending=False)


def catalog_coverage(recs, n_items):
    """Share of courses that appear in at least one list."""
    return len(np.unique(recs)) / n_items


def mean_popularity_percentile(recs, inter):
    """Average popularity percentile of recommended courses.

    100 is the most-reviewed course in training and 0 the least;
    values near 100 mean the model mostly repeats popular courses.
    """
    n_items = inter.shape[1]
    percentile = 100.0 * (1.0 - inter.pop_rank / max(n_items - 1, 1))
    return percentile[recs].mean()


def by_group(per_user, groups, order):
    """Hit rate per model within learner groups.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays.
    groups : numpy.ndarray
        Group label for each learner.
    order : list
        Group labels in display order.

    Returns
    -------
    pandas.DataFrame
        Rows are groups (with a ``learners`` count), columns models.
    """
    labels = pd.Series(groups)
    table = pd.DataFrame(
        {name: pd.Series(hit).groupby(labels).mean()
         for name, (hit, _) in per_user.items()}
    ).reindex(order)
    table.insert(0, "learners", labels.value_counts().reindex(order))
    return table


def debiased_samples(per_user, target_popularity, share, draws, seed):
    """Hit rate on test samples drawn against course popularity.

    Each draw keeps ``share`` of the evaluated learners, sampled
    without replacement with probability proportional to
    ``1 / n(target)``, the inverse of the training popularity of the
    learner's held-out course. Popular targets are thereby
    under-represented, which removes most of the advantage a model
    gains by recommending popular courses. Learners whose target never
    appears in training are left out.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays over the same learners.
    target_popularity : numpy.ndarray
        Training popularity of each learner's held-out course.
    share : float
    draws : int
    seed : int

    Returns
    -------
    pandas.DataFrame
        Indexed by model: mean hit rate and NDCG over the draws and the
        lowest and highest hit rate of a single draw. ``attrs`` holds
        the sample size, the mean training popularity of the sampled
        targets and the hit rate of every draw per model.
    """
    rng = np.random.default_rng(seed)
    eligible = np.flatnonzero(target_popularity > 0)
    weights = 1.0 / target_popularity[eligible]
    weights = weights / weights.sum()
    size = int(round(share * len(eligible)))
    hits = {name: [] for name in per_user}
    gains = {name: [] for name in per_user}
    sampled_popularity = []
    for _ in range(draws):
        chosen = rng.choice(eligible, size=size, replace=False, p=weights)
        sampled_popularity.append(target_popularity[chosen].mean())
        for name, (hit, ndcg) in per_user.items():
            hits[name].append(hit[chosen].mean())
            gains[name].append(ndcg[chosen].mean())
    table = pd.DataFrame({
        "hit_rate": {name: np.mean(values) for name, values in hits.items()},
        "draw_low": {name: np.min(values) for name, values in hits.items()},
        "draw_high": {name: np.max(values) for name, values in hits.items()},
        "ndcg": {name: np.mean(values) for name, values in gains.items()},
    })
    table.attrs["sample_size"] = size
    table.attrs["mean_target_popularity"] = float(np.mean(sampled_popularity))
    table.attrs["draws"] = {name: np.array(values)
                            for name, values in hits.items()}
    return table.sort_values("hit_rate", ascending=False)


def balanced_average(per_user, groups):
    """Hit rate averaged with equal weight for every learner group.

    The usual hit rate weights each learner equally, so the largest
    group decides it. The balanced version first averages within each
    group and then averages the group means, so every group counts
    the same however many learners it holds.

    Parameters
    ----------
    per_user : dict
        Model name to ``(hit, ndcg)`` arrays.
    groups : numpy.ndarray
        Group label for each learner.

    Returns
    -------
    pandas.DataFrame
        Indexed by model with the learner-weighted and the
        group-balanced hit rate and NDCG.
    """
    labels = pd.Series(groups)
    rows = []
    for name, (hit, ndcg) in per_user.items():
        rows.append({
            "model": name,
            "hit_rate": hit.mean(),
            "balanced_hit_rate": pd.Series(hit).groupby(labels).mean().mean(),
            "ndcg": ndcg.mean(),
            "balanced_ndcg": pd.Series(ndcg).groupby(labels).mean().mean(),
        })
    table = pd.DataFrame(rows).set_index("model")
    return table.sort_values("balanced_hit_rate", ascending=False)
