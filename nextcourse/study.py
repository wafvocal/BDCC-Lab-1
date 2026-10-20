"""Orchestration shared by the main run and the reliability reruns.

The same functions produce the main results, the stricter
identity-cut rerun and the global time split, so the three sets of
numbers differ only in their input data.
"""

import numpy as np
import pandas as pd

from nextcourse import evaluation, mining
from nextcourse import preparation as prep
from nextcourse import recommenders as rec

FAMILIES = {
    "Item CF": ("Item CF, implicit", "Item CF, explicit"),
    "ALS": ("ALS, implicit", "ALS, explicit"),
    "Association rules": ("Association rules",),
}
BASELINE = "Popularity baseline"
# A rule needs at least two learners to be a pattern, not one history
SMALLEST_COUNT = 2
PLANNED = {
    "popularity": "Popularity baseline",
    "rules": "Association rules",
    "cf_binary": "Item CF, implicit",
    "cf_stars": "Item CF, explicit",
    "als_implicit": "ALS, implicit",
    "als_explicit": "ALS, explicit",
}


def family_leaders(summary):
    """Best model of each family in ``summary`` order, then the baseline.

    Parameters
    ----------
    summary : pandas.DataFrame
        Indexed by model name and sorted best first.

    Returns
    -------
    list of str
    """
    leaders, covered = [], set()
    for name in summary.index:
        family = next((key for key, members in FAMILIES.items()
                       if name in members), None)
        if family is not None and family not in covered:
            leaders.append(name)
            covered.add(family)
    return leaders + [BASELINE]


def length_bands(lengths, edges):
    """Band label of each history length, such as 1, 2, 3-4 and 5+.

    Parameters
    ----------
    lengths : numpy.ndarray
        Number of training courses of each learner.
    edges : tuple of int
        Upper end of every band but the last, in increasing order; the
        last band holds every longer history.

    Returns
    -------
    tuple
        ``(labels, order)``: the band label of each learner and the
        band labels from the shortest to the longest histories.
    """
    bounds = [0, *edges]
    order = [str(high) if high - low == 1 else f"{low + 1}-{high}"
             for low, high in zip(bounds[:-1], bounds[1:])]
    order.append(f"{edges[-1] + 1}+")
    labels = pd.cut(lengths, [*bounds, np.inf], labels=order)
    return np.asarray(labels.astype(str)), order


def prepare_split(clean, cut, cfg):
    """Identity filtering and leave-latest-out split for one cut.

    Returns
    -------
    dict
        ``cap``, ``flagged`` (count), ``train`` and ``test`` Spark
        DataFrames (cached); ``test`` carries the ``tuning`` flag.
    """
    names = prep.name_profile(clean)
    flagged, cap = prep.flag_shared_names(names, cut)
    learners = prep.select_learners(clean, flagged, cfg.min_courses)
    train, test = prep.split_latest(learners, cfg.seed)
    test = test.withColumn("tuning",
                           prep.tuning_flag(cfg.seed, cfg.tune_share))
    return {"cap": cap, "flagged": flagged.count(),
            "train": train.cache(), "test": test.cache()}


def mine_rules(train, catalog, cfg):
    """FP-Growth and rule labelling on one training table.

    Returns
    -------
    tuple
        ``(itemsets, rules, n_baskets)`` as pandas tables and an int.
    """
    baskets = mining.make_baskets(train)
    model, n_baskets = mining.mine_itemsets(
        baskets, cfg.min_count, cfg.min_conf
    )
    itemsets = mining.itemsets_frame(model)
    rules = mining.rules_frame(model, itemsets, n_baskets, catalog)
    return itemsets, rules, n_baskets


def recommender_rules(train, setting):
    """Rules for the rule recommender at tuned thresholds.

    Parameters
    ----------
    train : pyspark.sql.DataFrame
        Training reviews of one protocol.
    setting : dict
        ``min_count`` and ``min_conf`` chosen by :func:`tune`.

    Returns
    -------
    pandas.DataFrame
        Output of :func:`mining.rule_list`.
    """
    model, _ = mining.mine_itemsets(mining.make_baskets(train),
                                    setting["min_count"],
                                    setting["min_conf"])
    return mining.rule_list(model)


def target_rows(inter, targets):
    """Row positions and target columns for a table of held-out rows.

    Parameters
    ----------
    inter : Interactions
    targets : pandas.DataFrame
        Columns ``reviewers`` and ``course_id``; one row per learner.

    Returns
    -------
    tuple of numpy.ndarray
        ``(rows, cols)``: the learners' rows in ``inter`` and the
        column of each held-out course (``-1`` when the course never
        appears in training). Learners unknown to ``inter`` are
        dropped.
    """
    rows = inter.user_index.get_indexer(targets["reviewers"])
    cols = inter.item_index.get_indexer(targets["course_id"])
    known = rows >= 0
    order = np.argsort(rows[known], kind="stable")
    return rows[known][order], cols[known][order]


def score_lists(score, inter, rows, cols, cfg, sparse_scores=False):
    """Top-k lists and per-learner metrics for one scorer.

    Returns
    -------
    dict
        ``recs`` and ``filled`` (``(hit, ndcg)`` arrays); with
        ``sparse_scores`` also ``evidence_only``, which ignores list
        positions filled by popularity because the score was 0.
    """
    recs, top = rec.top_k(score, inter, cfg.k, cfg.batch, rows)
    result = {"recs": recs, "filled": evaluation.per_user_metrics(
        evaluation.hit_positions(recs, cols))}
    if sparse_scores:
        result["evidence_only"] = evaluation.per_user_metrics(
            evaluation.hit_positions(recs, cols, valid=top > 0)
        )
    return result


def score_models(spark, inter, targets, rules, params, cfg, factors=None):
    """Score every planned recommender on one set of held-out courses.

    Parameters
    ----------
    spark : pyspark.sql.SparkSession
    inter : Interactions
        Built from the training table of the protocol.
    targets : pandas.DataFrame
        One held-out course per evaluated learner.
    rules : pandas.DataFrame
        Association rules mined from the same training table at the
        tuned thresholds (columns ``antecedent``, ``consequent`` and
        ``confidence``).
    params : dict
        Tuned settings from :func:`tune`.
    cfg : Config
    factors : dict, optional
        ALS factors already fitted on the same training table with
        ``params`` (keys ``als_implicit`` and ``als_explicit``); the
        models are refitted only when this is omitted.

    Returns
    -------
    dict
        ``rows`` and ``targets`` (row positions and target columns),
        ``per_user`` (model name to ``(hit, ndcg)``), ``evidence``
        (same for the no-fill variants), ``lists`` (model name to
        top-k lists), ``similarity`` (binary item CF similarity),
        ``rule_score`` (scorer), ``factors`` and ``applicable`` (share
        of learners with at least one applicable rule).
    """
    rows, cols = target_rows(inter, targets)
    if factors is None:
        factors = {
            model: rec.fit_als(spark, inter, model == "als_implicit",
                               iters=cfg.als_iters, seed=cfg.seed,
                               **_with_alpha(params[model]))
            for model in ("als_implicit", "als_explicit")
        }
    rule_score, applicable = rec.rule_scorer(rules, inter)
    binary_score, similarity = rec.item_cf_scorer(
        inter.binary, params["neighbors_binary"]
    )
    star_score, _ = rec.item_cf_scorer(
        inter.stars, params["neighbors_stars"]
    )
    scorers = {
        "popularity": (rec.popularity_scorer(inter), False),
        "rules": (rule_score, True),
        "cf_binary": (binary_score, True),
        "cf_stars": (star_score, True),
        "als_implicit": (rec.als_scorer(*factors["als_implicit"]), False),
        "als_explicit": (rec.als_scorer(*factors["als_explicit"]), False),
    }
    per_user, evidence, lists = {}, {}, {}
    for key, (score, sparse_scores) in scorers.items():
        name = PLANNED[key]
        result = score_lists(score, inter, rows, cols, cfg, sparse_scores)
        per_user[name] = result["filled"]
        lists[name] = result["recs"]
        if sparse_scores:
            evidence[name] = result["evidence_only"]
    return {"rows": rows, "targets": cols, "per_user": per_user,
            "evidence": evidence, "lists": lists, "similarity": similarity,
            "rule_score": rule_score, "factors": factors,
            "applicable": applicable}


def run_protocol(spark, train, test, rules, params, cfg):
    """Build interactions and score the planned models on test learners.

    The learners reserved for tuning are removed from ``test`` first,
    so the evaluated population matches the main run.
    """
    inter = rec.Interactions(train)
    evaluated = test[~test["tuning"]]
    run = score_models(spark, inter, evaluated, rules, params, cfg)
    run["inter"] = inter
    return run


def tune(spark, inter, targets, cfg, baskets, rating_track=True):
    """Coarse-to-fine search for rule, item CF and ALS settings.

    Item CF tries every neighborhood size. The rule recommender
    searches its support count and minimum confidence on a grid whose
    axes are extended past an edge, as described below for ALS. Each
    ALS model first
    searches regularization (and, for implicit ALS, the confidence
    scale) at ``cfg.grid_rank``; when the best value sits on the edge
    of its axis, the axis is extended geometrically, up to
    ``cfg.max_extensions`` times. The remaining ranks are then tried
    at the best setting. Models are fitted once on the full training
    table and judged on the held-out courses of the tuning learners.
    The RMSE track for explicit ALS searches regularization at
    ``cfg.grid_rank`` only.

    Parameters
    ----------
    spark : pyspark.sql.SparkSession
    inter : Interactions
        Training interactions; the same table is used for testing.
    targets : pandas.DataFrame
        Held-out courses of the tuning learners.
    cfg : Config
    baskets : pyspark.sql.DataFrame
        Training baskets of the same learners
        (:func:`mining.make_baskets`), mined for the rule grid.
    rating_track : bool
        Also tune explicit ALS on centered stars for RMSE.

    Returns
    -------
    dict
        ``grid`` (every setting tried), ``params`` (best setting per
        model), ``rules`` (rule table of the best rule setting),
        ``factors`` (ALS factors of the best setting of each
        ALS model) and ``implicit_factors`` (factors of every implicit
        ALS setting tried, keyed by ``(rank, reg, alpha)``).
    """
    rows, cols = target_rows(inter, targets)
    records = []
    for kind, matrix in (("binary", inter.binary), ("stars", inter.stars)):
        for size in cfg.neighbors:
            score, _ = rec.item_cf_scorer(matrix, size)
            hit, ndcg = validation_scores(score, inter, rows, cols, cfg)
            records.append({"model": f"item_cf_{kind}", "neighbors": size,
                            "hit_rate": hit, "ndcg": ndcg})
    best_rules = _tune_rules(baskets, inter, rows, cols, cfg, records)
    store = {}
    tracks = [("als_implicit", True, 0.0), ("als_explicit", False, 0.0)]
    if rating_track:
        offset = float(inter.stars.data.mean())
        tracks.append(("als_explicit_rmse", False, offset))
    held_stars = None
    if rating_track:
        held_stars = targets[["reviewers", "course_id", "rating"]]
    for model, implicit, offset in tracks:
        def evaluate(rank, reg, alpha, model=model, implicit=implicit,
                     offset=offset):
            """Fit one setting, record it and keep its factors."""
            factors = rec.fit_als(spark, inter, implicit, rank, reg, alpha,
                                  cfg.als_iters, cfg.seed, offset=offset)
            hit, ndcg = validation_scores(rec.als_scorer(*factors), inter,
                                          rows, cols, cfg)
            error = np.nan
            if model == "als_explicit_rmse":
                error = rating_error(factors, inter, held_stars, offset)
            records.append({"model": model, "rank": rank, "reg": reg,
                            "alpha": alpha, "hit_rate": hit, "ndcg": ndcg,
                            "rmse": error})
            store[(model, rank, reg, alpha)] = factors
            return -error if model == "als_explicit_rmse" else hit
        alphas = cfg.alphas if implicit else (1.0,)
        ranks = (cfg.grid_rank,) if offset else cfg.ranks
        _coarse_to_fine(evaluate, cfg, alphas, ranks)
    grid = pd.DataFrame(records)
    params = _best_params(grid)
    keep = {}
    for model in ("als_implicit", "als_explicit", "als_explicit_rmse"):
        if model in params:
            setting = params[model]
            keep[model] = store[(model, setting["rank"], setting["reg"],
                                 setting.get("alpha", 1.0))]
    implicit = {key[1:]: factors for key, factors in store.items()
                if key[0] == "als_implicit"}
    return {"grid": grid, "params": params, "rules": best_rules,
            "factors": keep, "implicit_factors": implicit}


def _tune_rules(baskets, inter, rows, cols, cfg, records):
    """Search the support count and minimum confidence of the rules.

    Every count of ``cfg.rule_counts`` is combined with every
    confidence of ``cfg.rule_confs``. FP-Growth runs once per count at
    the lowest confidence, and higher confidences filter that table.
    When the best value of an axis lies on its edge, the axis is
    extended by one geometric step, at most ``cfg.max_extensions``
    times; counts are rounded to whole learners and never fall below
    2. Ties in hit rate and NDCG go to the larger count and then the
    larger confidence, that is, to the smaller rule set.

    Returns
    -------
    pandas.DataFrame
        Rules of the best setting (:func:`mining.rule_list`).
    """
    tables, scores = {}, {}

    def visit(count, conf):
        """Score one pair of thresholds once and cache the result."""
        key = (count, conf)
        if key in scores:
            return scores[key]
        table, floor = tables.get(count, (None, None))
        if table is None or conf < floor:
            model, _ = mining.mine_itemsets(baskets, count, conf)
            table, floor = mining.rule_list(model), conf
            tables[count] = (table, floor)
        part = table[table["confidence"] >= conf]
        score, _ = rec.rule_scorer(part, inter)
        hit, ndcg = validation_scores(score, inter, rows, cols, cfg)
        records.append({"model": "rules", "min_count": count,
                        "min_conf": conf, "rules": len(part),
                        "hit_rate": hit, "ndcg": ndcg})
        scores[key] = (hit, ndcg, count, conf)
        return scores[key]

    counts, confs = sorted(cfg.rule_counts), sorted(cfg.rule_confs)
    for count in counts:
        for conf in confs:
            visit(count, conf)
    for axis in (counts, confs):
        for _ in range(cfg.max_extensions):
            _, _, best_count, best_conf = max(scores.values())
            value = best_count if axis is counts else best_conf
            if len(axis) < 2 or value not in (axis[0], axis[-1]):
                break
            # One geometric step past the edge: 10, 20 -> 5 or 40
            if value == axis[0]:
                step = axis[0] * axis[0] / axis[1]
            else:
                step = axis[-1] * axis[-1] / axis[-2]
            if axis is counts:
                step = int(round(step))
                if step < SMALLEST_COUNT or step in axis:
                    break
            if step < axis[0]:
                axis.insert(0, step)
            else:
                axis.append(step)
            if axis is counts:
                visit(step, best_conf)
            else:
                visit(best_count, step)
    _, _, best_count, best_conf = max(scores.values())
    table, _ = tables[best_count]
    return table[table["confidence"] >= best_conf].reset_index(drop=True)


def _coarse_to_fine(evaluate, cfg, alphas, ranks):
    """Search reg x alpha at one rank, extend edges, then try ranks."""
    scores = {}

    def visit(rank, reg, alpha):
        """Evaluate a setting once and cache its score."""
        key = (rank, reg, alpha)
        if key not in scores:
            scores[key] = evaluate(rank, reg, alpha)
        return scores[key]

    regs, alpha_axis = list(cfg.regs), list(alphas)
    for reg in regs:
        for alpha in alpha_axis:
            visit(cfg.grid_rank, reg, alpha)
    for axis_name in ("reg", "alpha"):
        axis = regs if axis_name == "reg" else alpha_axis
        for _ in range(cfg.max_extensions):
            best = max((key for key in scores if key[0] == cfg.grid_rank),
                       key=scores.get)
            value = best[1] if axis_name == "reg" else best[2]
            if len(axis) < 2 or value not in (axis[0], axis[-1]):
                break
            # One geometric step past the edge: 10, 100 -> 1000
            if value == axis[-1]:
                axis.append(axis[-1] * axis[-1] / axis[-2])
                new_value = axis[-1]
            else:
                axis.insert(0, axis[0] * axis[0] / axis[1])
                new_value = axis[0]
            if axis_name == "reg":
                visit(cfg.grid_rank, new_value, best[2])
            else:
                visit(cfg.grid_rank, best[1], new_value)
    best = max(scores, key=scores.get)
    for rank in ranks:
        visit(rank, best[1], best[2])


def _ranked(grid, model):
    """Rows of one model, best first, with a deterministic order."""
    part = grid[grid["model"] == model]
    if model == "rules":
        return part.sort_values(["hit_rate", "ndcg", "min_count",
                                 "min_conf"], ascending=False)
    if model == "als_explicit_rmse":
        return part.sort_values(["rmse", "rank", "reg"])
    columns = ["hit_rate", "ndcg"]
    extra = [name for name in ("neighbors", "rank", "reg", "alpha")
             if name in part and part[name].notna().any()]
    return part.sort_values(columns + extra,
                            ascending=[False, False] + [True] * len(extra))


def _best_params(grid):
    """Best setting of every model in the grid."""
    params = {}
    for kind in ("binary", "stars"):
        best = _ranked(grid, f"item_cf_{kind}").iloc[0]
        params[f"neighbors_{kind}"] = int(best["neighbors"])
    best = _ranked(grid, "rules").iloc[0]
    params["rules"] = {"min_count": int(best["min_count"]),
                       "min_conf": float(best["min_conf"])}
    for model in ("als_implicit", "als_explicit", "als_explicit_rmse"):
        part = _ranked(grid, model)
        if len(part):
            params[model] = _als_params(part.iloc[0],
                                        model == "als_implicit")
    return params


def validation_scores(score, inter, rows, cols, cfg):
    """Mean hit rate and NDCG of one scorer on the given learners."""
    recs, _ = rec.top_k(score, inter, cfg.k, cfg.batch, rows)
    hit, ndcg = evaluation.per_user_metrics(
        evaluation.hit_positions(recs, cols)
    )
    return hit.mean(), ndcg.mean()


def _with_alpha(setting):
    """ALS keyword arguments with ``alpha`` filled for explicit models."""
    return {"alpha": 1.0, **setting}


def rating_error(factors, inter, held_out, offset=0.0):
    """RMSE of ALS star predictions on held-out learner-course pairs.

    Pairs whose learner or course is unknown to ``inter`` are skipped.

    Parameters
    ----------
    factors : tuple of numpy.ndarray
        ``(user_factors, item_factors)`` from :func:`rec.fit_als`.
    inter : Interactions
    held_out : pandas.DataFrame
        Columns ``reviewers``, ``course_id`` and ``rating``.
    offset : float
        Constant added to every prediction (the value subtracted
        before fitting).

    Returns
    -------
    float
    """
    user_factors, item_factors = factors
    rows = inter.user_index.get_indexer(held_out["reviewers"])
    cols = inter.item_index.get_indexer(held_out["course_id"])
    known = (rows >= 0) & (cols >= 0)
    predicted = offset + np.einsum(
        "ij,ij->i", user_factors[rows[known]], item_factors[cols[known]]
    )
    observed = held_out["rating"].to_numpy()[known]
    return float(np.sqrt(np.mean((predicted - observed) ** 2)))


def _als_params(row, implicit):
    """Extract ALS keyword arguments from a grid row."""
    params = {"rank": int(row["rank"]), "reg": float(row["reg"])}
    if implicit:
        params["alpha"] = float(row["alpha"])
    return params
