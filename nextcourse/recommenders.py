"""Scorers that turn a learner's history into course scores.

Every recommender in the study is expressed as a *scorer*: a function
``score(rows)`` that returns a dense block of shape
``(len(rows), n_items)`` for the learners at the given row positions.
:func:`top_k` then ranks every block the same way, so the models
differ only in their scores and never in tie-breaking or filtering.
"""

import numpy as np
import pandas as pd
import scipy.sparse as sp
from pyspark.ml.recommendation import ALS
from pyspark.sql import functions as F

# Scores equal to this many decimals count as ties, so rounding noise in
# the matrix products never decides the order of two courses
SCORE_DECIMALS = 10


class Interactions:
    """Index maps and sparse matrices built from a training table.

    Parameters
    ----------
    train : pandas.DataFrame
        Columns ``reviewers``, ``course_id`` and ``rating``; one row
        per learner-course.

    Attributes
    ----------
    users, items : numpy.ndarray
        Sorted learner names and course ids; row and column order.
    user_index, item_index : pandas.Index
        Fast label-to-position lookup.
    binary : scipy.sparse.csr_matrix
        1 where a learner reviewed a course (implicit feedback).
    stars : scipy.sparse.csr_matrix
        The star rating at the same positions (explicit feedback).
    popularity : numpy.ndarray
        Number of training learners per course.
    pop_rank : numpy.ndarray
        Rank of each course by popularity (0 = most reviewed); the
        shared tie-breaker for every model.
    """

    def __init__(self, train):
        self.users = np.sort(train["reviewers"].unique())
        self.items = np.sort(train["course_id"].unique())
        self.user_index = pd.Index(self.users)
        self.item_index = pd.Index(self.items)
        rows = self.user_index.get_indexer(train["reviewers"])
        cols = self.item_index.get_indexer(train["course_id"])
        shape = (len(self.users), len(self.items))
        ones = np.ones(len(train), dtype=np.float64)
        stars = train["rating"].to_numpy(dtype=np.float64)
        self.binary = sp.csr_matrix((ones, (rows, cols)), shape=shape)
        self.stars = sp.csr_matrix((stars, (rows, cols)), shape=shape)
        self.popularity = np.asarray(self.binary.sum(axis=0)).ravel()
        order = np.argsort(-self.popularity, kind="stable")
        self.pop_rank = np.empty(len(order), dtype=np.int64)
        self.pop_rank[order] = np.arange(len(order))
        self._ratings = None

    def ratings_frame(self, spark):
        """Cached Spark table of integer ids and stars for ALS.

        The table is built once per training set and reused by every
        ALS fit, so a grid search does not convert the same pandas
        data to Spark again for each setting.
        """
        if self._ratings is None:
            coo = self.stars.tocoo()
            table = pd.DataFrame({
                "user": coo.row.astype(np.int32),
                "item": coo.col.astype(np.int32),
                "rating": coo.data.astype(np.float32),
            })
            self._ratings = spark.createDataFrame(table).cache()
            self._ratings.count()
        return self._ratings

    def release(self):
        """Drop the cached Spark ratings table."""
        if self._ratings is not None:
            self._ratings.unpersist()
            self._ratings = None

    @property
    def shape(self):
        """``(n_users, n_items)``."""
        return self.binary.shape

    def history_length(self):
        """Number of training courses per learner, in row order."""
        return np.diff(self.binary.indptr)


def popularity_scorer(inter):
    """Score every course by its training popularity.

    This is the non-personalized baseline: each learner receives the
    most-reviewed courses they have not reviewed yet.
    """
    def score(rows):
        """Popularity counts repeated for the learners in ``rows``."""
        return np.broadcast_to(inter.popularity, (len(rows), inter.shape[1]))
    return score


def item_cosine(matrix, row_normalize=False):
    """Cosine similarity between the columns (courses) of a matrix.

    Parameters
    ----------
    matrix : scipy.sparse.csr_matrix
        Learner-by-course matrix (binary or stars), not mean-centered.
    row_normalize : bool
        Scale each learner's row to unit length before the columns are
        compared. A learner with ``n`` courses then adds about ``1/n``
        to the similarity of each pair of their courses instead of 1,
        so long histories no longer dominate the similarities.

    Returns
    -------
    numpy.ndarray
        Dense ``(n_items, n_items)`` similarity with a zero diagonal,
        so a course never counts as its own neighbor.
    """
    if row_normalize:
        lengths = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=1)))
        lengths = lengths.ravel()
        lengths[lengths == 0] = 1.0
        matrix = sp.diags(1.0 / lengths) @ matrix
    norms = np.sqrt(np.asarray(matrix.multiply(matrix).sum(axis=0)))
    norms = norms.ravel()
    norms[norms == 0] = 1.0
    scaled = sp.csr_matrix(matrix @ sp.diags(1.0 / norms))
    similarity = (scaled.T @ scaled).toarray()
    np.fill_diagonal(similarity, 0.0)
    return similarity


def keep_neighbors(similarity, neighbors):
    """Keep each course's ``neighbors`` most similar courses.

    Row ``i`` keeps its largest ``neighbors`` entries, so course
    ``j`` stays a neighbor of ``i`` only when it is among the most
    similar courses to ``i``; the rest are set to zero.
    ``neighbors = 0`` keeps the full matrix.
    """
    if neighbors <= 0 or neighbors >= similarity.shape[1]:
        return similarity
    pruned = np.zeros_like(similarity)
    # Columns of the largest entries of each row, in any order
    top = np.argpartition(-similarity, neighbors - 1, axis=1)
    top = top[:, :neighbors]
    rows = np.arange(similarity.shape[0])[:, None]
    pruned[rows, top] = similarity[rows, top]
    return pruned


def item_cf_scorer(matrix, neighbors, row_normalize=False):
    """Item-based CF: sum of similarities to the learner's courses.

    The score of course ``j`` for learner ``u`` is
    ``sum_i r_ui * s_ij`` over the courses ``i`` in the learner's
    history, where ``r_ui`` is 1 (binary) or the star rating.

    Parameters
    ----------
    matrix : scipy.sparse.csr_matrix
        Binary or star matrix of the training learners.
    neighbors : int
        Neighbors kept per course; ``0`` keeps all.
    row_normalize : bool
        Passed to :func:`item_cosine`; scoring still uses ``matrix``.

    Returns
    -------
    tuple
        ``(score, similarity)`` where ``score`` is the scorer and
        ``similarity`` the pruned similarity matrix it uses.
    """
    similarity = keep_neighbors(
        item_cosine(matrix, row_normalize), neighbors
    )

    def score(rows):
        """Summed similarities for the learners in ``rows``."""
        return matrix[rows] @ similarity
    return score, similarity


def fit_als(spark, inter, implicit, rank, reg, alpha, iters, seed,
            binary_confidence=False, offset=0.0):
    """Fit Spark ALS and return dense factor matrices.

    Parameters
    ----------
    spark : pyspark.sql.SparkSession
    inter : Interactions
        Supplies integer ids and the cached ratings table.
    implicit : bool
        ``True`` fits the implicit-feedback model, ``False`` the
        explicit rating model.
    rank, reg, alpha, iters, seed
        ALS hyperparameters; ``alpha`` only matters when implicit.
    binary_confidence : bool
        For the implicit model, use 1 for every review instead of the
        star rating as the strength ``r_ui`` (ablation).
    offset : float
        Constant subtracted from every rating before fitting, for
        example the global mean star. Spark's ALS has no bias term,
        so an explicit model that should predict stars needs this
        offset added back to its predictions.

    Returns
    -------
    tuple of numpy.ndarray
        ``(user_factors, item_factors)`` aligned with the rows and
        columns of ``inter``.
    """
    ratings = inter.ratings_frame(spark)
    if binary_confidence:
        ratings = ratings.withColumn("rating", F.lit(1.0))
    if offset:
        ratings = ratings.withColumn("rating", F.col("rating") - offset)
    blocks = min(spark.sparkContext.defaultParallelism, 8)
    model = ALS(
        userCol="user", itemCol="item", ratingCol="rating",
        rank=rank, regParam=reg, alpha=alpha, maxIter=iters,
        implicitPrefs=implicit, seed=seed, coldStartStrategy="drop",
        numUserBlocks=blocks, numItemBlocks=blocks,
    ).fit(ratings)
    user_factors = _factors(model.userFactors, inter.shape[0], rank)
    item_factors = _factors(model.itemFactors, inter.shape[1], rank)
    return user_factors, item_factors


def _factors(frame, size, rank):
    """Collect an ALS factor DataFrame into a dense array."""
    table = frame.toPandas()
    out = np.zeros((size, rank))
    out[table["id"].to_numpy()] = np.vstack(table["features"].to_numpy())
    return out


def als_scorer(user_factors, item_factors):
    """Score courses by the dot product of ALS factors."""
    def score(rows):
        """Factor dot products for the learners in ``rows``."""
        return user_factors[rows] @ item_factors.T
    return score


def rule_scorer(rules, inter):
    """Score courses by the most confident rule that applies.

    A rule ``A -> c`` applies to a learner whose training history
    contains every course in ``A``. The score of ``c`` is the highest
    confidence among the applicable rules for ``c``; courses with no
    applicable rule score 0. Rules are grouped by antecedent, so the
    learners who hold an antecedent are found once for all of its
    consequents.

    Parameters
    ----------
    rules : pandas.DataFrame
        Columns ``antecedent`` (tuple of course ids), ``consequent``
        and ``confidence``.
    inter : Interactions

    Returns
    -------
    tuple
        ``(score, applicable)`` where ``applicable`` is the share of
        learners with at least one applicable rule for a course
        outside their history.
    """
    scores = np.zeros(inter.shape, dtype=np.float32)
    columns = inter.binary.tocsc()
    item_pos = inter.item_index
    for ante, group in rules.groupby("antecedent", sort=False):
        ante_idx = item_pos.get_indexer(list(ante))
        cons_idx = item_pos.get_indexer(group["consequent"])
        known = cons_idx >= 0
        if (ante_idx < 0).any() or not known.any():
            continue
        # Learners whose history holds every course of the antecedent
        has_all = np.asarray(columns[:, ante_idx].sum(axis=1)).ravel()
        users = np.flatnonzero(has_all == len(ante_idx))
        block = np.ix_(users, cons_idx[known])
        confidence = group["confidence"].to_numpy(np.float32)[known]
        scores[block] = np.maximum(scores[block], confidence)
    fresh = scores > 0
    history_rows, history_cols = inter.binary.nonzero()
    fresh[history_rows, history_cols] = False
    applicable = fresh.any(axis=1).mean()

    def score(rows):
        """Precomputed rule scores for the learners in ``rows``."""
        return scores[rows]
    return score, applicable


def top_k(score, inter, k, batch, rows=None):
    """Rank courses for learners with one shared rule set.

    Courses already in the learner's training history are excluded.
    Ties in the score, including the many exact zeros of sparse
    models, are broken by popularity rank, so a model that has no
    evidence for a position fills it with the most popular unseen
    course.

    Parameters
    ----------
    score : callable
        Scorer as described in the module docstring.
    inter : Interactions
    k : int
        List length.
    batch : int
        Learners scored per block (bounds memory).
    rows : numpy.ndarray, optional
        Row positions to rank; all learners when omitted.

    Returns
    -------
    tuple of numpy.ndarray
        ``(recs, top_scores)``, both ``(len(rows), k)``: course column
        positions in rank order and the score of each.
    """
    if rows is None:
        rows = np.arange(inter.shape[0])
    recs = np.empty((len(rows), k), dtype=np.int64)
    top_scores = np.empty((len(rows), k))
    for start in range(0, len(rows), batch):
        block_rows = rows[start:start + batch]
        block = np.array(score(block_rows), dtype=np.float64)
        seen_rows, seen_cols = inter.binary[block_rows].nonzero()
        block[seen_rows, seen_cols] = -np.inf
        tie = np.broadcast_to(inter.pop_rank, block.shape)
        # Highest score first; equal scores go to the more popular course
        order = np.lexsort((tie, -np.round(block, SCORE_DECIMALS)),
                           axis=-1)[:, :k]
        stop = start + len(block_rows)
        recs[start:stop] = order
        top_scores[start:stop] = np.take_along_axis(block, order, axis=1)
    return recs, top_scores


def explain_item_cf(history_cols, ratings, similarity, recs):
    """Course in the history that adds most to each recommendation.

    Parameters
    ----------
    history_cols : numpy.ndarray
        Column positions of one learner's training courses.
    ratings : numpy.ndarray
        The learner's value for each of those courses (1 or stars).
    similarity : numpy.ndarray
        Similarity matrix used by the item CF scorer.
    recs : numpy.ndarray
        Recommended column positions for the same learner.

    Returns
    -------
    tuple of numpy.ndarray
        ``(source_cols, shares)``: for each recommendation, the
        history course with the largest term ``r_ui * s_ij`` and that
        term's share of the total score (``nan`` when the score is 0).
    """
    terms = ratings[:, None] * similarity[np.ix_(history_cols, recs)]
    totals = terms.sum(axis=0)
    best = terms.argmax(axis=0)
    shares = np.full(len(recs), np.nan)
    positive = totals > 0
    shares[positive] = terms[best, np.arange(len(recs))][positive] / (
        totals[positive]
    )
    return history_cols[best], shares


def recommend_for(course_ids, inter, similarity, k):
    """Item CF recommendations for an arbitrary list of courses.

    This scores a learner who is not in the training data, for
    example a new learner who names the courses they have finished.
    Unknown course ids are ignored; ties and positions without
    evidence are filled by popularity, exactly as in :func:`top_k`.

    Parameters
    ----------
    course_ids : list of str
        Courses the learner has completed.
    inter : Interactions
    similarity : numpy.ndarray
        Binary item CF similarity matrix.
    k : int

    Returns
    -------
    tuple
        ``(recs, scores, known)``: recommended column positions,
        their scores and the column positions of the recognized input
        courses.
    """
    known = inter.item_index.get_indexer(list(course_ids))
    known = known[known >= 0]
    scores = similarity[known].sum(axis=0)
    scores[known] = -np.inf
    order = np.lexsort((inter.pop_rank,
                        -np.round(scores, SCORE_DECIMALS)))[:k]
    return order, scores[order], known
