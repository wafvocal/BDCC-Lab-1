"""Run settings for the next-course study.

Every tunable value in the notebook comes from :class:`Config`, so a
rerun with different settings never requires editing the code cells.
The data folder, the Spark master and the scratch folder are read
from environment variables and otherwise default to the shared folder
on Jojie, to local mode on all cores and to a private temporary folder
outside the project, so no processed data are written next to the
notebook.
"""

import os
import tempfile
from dataclasses import dataclass, field

DATA_ENV = "NEXTCOURSE_DATA"
MASTER_ENV = "NEXTCOURSE_MASTER"
WORK_ENV = "NEXTCOURSE_WORK"
DEFAULT_DATA_DIR = "/mnt/data/public/coursera-reviews"
DEFAULT_MASTER = "local[*]"


def _data_dir():
    """Return the data folder from the environment or the default."""
    return os.environ.get(DATA_ENV, DEFAULT_DATA_DIR)


def _master():
    """Return the Spark master URL from the environment or the default."""
    return os.environ.get(MASTER_ENV, DEFAULT_MASTER)


def _work_dir():
    """Return the scratch folder from the environment or a new one.

    The default is a new folder in the system temporary directory,
    readable only by the current user. The notebook deletes it at the
    end of the run and when the kernel exits.
    """
    return os.environ.get(WORK_ENV) or tempfile.mkdtemp(prefix="nextcourse-")


@dataclass(frozen=True)
class Config:
    """Settings shared by every stage of the pipeline.

    Attributes
    ----------
    data_dir : str
        Folder holding ``Coursera_reviews.csv`` and
        ``Coursera_courses.csv``.
    master : str
        Spark master URL, for example ``local[*]``.
    work_dir : str
        Scratch folder for the staged Parquet tables, ALS checkpoints
        and the Spark log; deleted when the run ends.
    cut : float
        Percentile of distinct courses per name above which a name
        is treated as shared (0.99 removes the top 1 percent).
    strict_cut : float
        Stricter percentile used for the sensitivity rerun.
    min_courses : int
        Fewest distinct courses a learner needs to stay in the study.
    k : int
        Length of every recommendation list.
    seed : int
        Seed for tie-breaking, ALS initialization and resampling.
    tune_share : float
        Share of learners, chosen by a seeded hash of the name, whose
        held-out course is used for tuning and never for testing.
    min_count : int
        Absolute support threshold of the reported itemsets, rules
        and sequences (RQ1) and of the rule reliability tests.
    min_conf : float
        Lowest confidence of the reported association rules.
    max_pattern_len : int
        Most courses in one sequential pattern returned by PrefixSpan.
    neighbors : tuple
        Candidate neighborhood sizes for item-based CF; ``0`` keeps
        every neighbor.
    grid_rank : int
        ALS rank used while the regularization and confidence
        settings are searched.
    ranks, regs, alphas : tuple
        Starting ALS grid; ``regs`` and ``alphas`` are extended past
        an edge when the best value lies on it, ``ranks`` is fixed.
    rule_counts, rule_confs : tuple
        Starting grid of support counts and minimum confidences for
        the rule recommender; like the ALS axes, an axis is extended
        past an edge when the best value lies on it.
    max_extensions : int
        Most times one grid axis may be extended.
    als_iters : int
        ALS iterations per fit.
    check_seeds : tuple
        Extra ALS seeds for the initialization check.
    check_iters : int
        Iterations for the convergence check.
    n_boot : int
        Bootstrap resamples for confidence intervals.
    n_perm : int
        Sign-flip permutations for paired tests.
    batch : int
        Learners scored per block when building top-k lists.
    display_count : int
        Fewest learners a rule must cover to appear in the rule tables
        of the notebook (mining still uses ``min_count``).
    time_quantile : float
        Share of retained reviews that fall on or before the cutoff
        date of the global time split.
    strong_order : float
        Direction share above which a pair counts as strongly ordered.
    rule_alpha : float
        Family-wise error rate for the rule significance test.
    n_subsamples : int
        Random half-samples of learners for stability selection.
    stability_cut : float
        Lowest selection frequency of a stable rule.
    debias_share : float
        Share of test learners kept in each popularity-debiased
        test sample.
    debias_draws : int
        Number of popularity-debiased test samples.
    demo_seed : int
        Seed that draws the test learner whose item CF list the
        stand-alone recommender must reproduce.
    star_scale : tuple
        Lowest and highest star a review can give.
    top_course_share : float
        Share of the most-reviewed courses whose share of all reviews
        is reported as a measure of concentration.
    text_quantiles : tuple
        Quantiles of the number of words per review text that are
        reported.
    quantile_accuracy : int
        Accuracy of Spark's approximate percentiles; larger is more
        exact.
    constant_rater_courses : int
        Fewest courses a learner needs for the second share of
        learners who give every course the same star.
    history_edges : tuple
        Upper ends of the history-length bands; the last band holds
        every longer history, so ``(1, 2, 4)`` gives 1, 2, 3-4 and 5+.
    rescored_settings : int
        Best implicit ALS settings rescored on the evaluated learners.
    check_rules : int
        Single-antecedent rules whose p-values are cross-checked
        against SciPy's Fisher test.
    """

    data_dir: str = field(default_factory=_data_dir)
    master: str = field(default_factory=_master)
    work_dir: str = field(default_factory=_work_dir)
    cut: float = 0.99
    strict_cut: float = 0.95
    min_courses: int = 2
    k: int = 10
    seed: int = 42
    tune_share: float = 0.2
    min_count: int = 20
    min_conf: float = 0.05
    max_pattern_len: int = 3
    neighbors: tuple = (10, 20, 50, 0)
    grid_rank: int = 32
    ranks: tuple = (16, 32, 64)
    regs: tuple = (0.1, 1.0, 10.0, 100.0)
    alphas: tuple = (1.0, 10.0, 40.0)
    rule_counts: tuple = (5, 10, 20, 50)
    rule_confs: tuple = (0.01, 0.05, 0.1)
    max_extensions: int = 2
    als_iters: int = 15
    check_seeds: tuple = (7, 2024)
    check_iters: int = 30
    n_boot: int = 1000
    n_perm: int = 5000
    batch: int = 4096
    display_count: int = 50
    time_quantile: float = 0.8
    strong_order: float = 0.8
    rule_alpha: float = 0.05
    n_subsamples: int = 100
    stability_cut: float = 0.9
    debias_share: float = 0.2
    debias_draws: int = 10
    demo_seed: int = 2026
    star_scale: tuple = (1, 5)
    top_course_share: float = 0.1
    text_quantiles: tuple = (0.5, 0.9)
    quantile_accuracy: int = 100000
    constant_rater_courses: int = 3
    history_edges: tuple = (1, 2, 4)
    rescored_settings: int = 3
    check_rules: int = 25
