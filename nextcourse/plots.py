"""Figures for the notebook, drawn with one shared style.

Colors follow a validated categorical order (blue, orange, aqua),
marks are thin, gridlines are hairlines and text never takes a data
color. Every function saves a PNG under ``figures/`` and returns
the matplotlib figure so the notebook displays it inline.
"""

import os

import matplotlib.pyplot as plt
import numpy as np

SURFACE = "#fcfcfb"
INK = "#0b0b0b"
INK_SOFT = "#52514e"
GRID = "#e4e3df"
MUTED = "#a3a29c"
SERIES = ("#2a78d6", "#eb6834", "#1baf7a")


def use_style():
    """Apply the shared matplotlib style."""
    plt.rcParams.update({
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_SOFT,
        "axes.titlecolor": INK,
        "axes.titlesize": 11,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "axes.labelsize": 9.5,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "xtick.color": INK_SOFT,
        "ytick.color": INK_SOFT,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.frameon": False,
        "legend.fontsize": 8.5,
        "lines.linewidth": 2.0,
        "font.size": 9.5,
        "savefig.dpi": 150,
        "savefig.bbox": "tight",
    })


def _save(fig, name, folder="figures"):
    """Save a figure as PNG and return it."""
    os.makedirs(folder, exist_ok=True)
    fig.savefig(os.path.join(folder, name + ".png"))
    return fig


def _bars(axis, labels, values, color=SERIES[0], width=0.6):
    """Draw thin vertical bars with values at the caps."""
    positions = np.arange(len(labels))
    axis.bar(positions, values, width=width, color=color)
    axis.set_xticks(positions, labels)
    axis.grid(axis="x", visible=False)
    return positions


def data_profile(copies, ratings, yearly, course_counts, top_share):
    """Four-panel overview of the raw review log.

    Parameters
    ----------
    copies : pandas.DataFrame
        ``copies`` and ``rows`` from the duplicate profile.
    ratings : pandas.Series
        Review counts indexed by star rating.
    yearly : pandas.Series
        Review counts indexed by year.
    course_counts : numpy.ndarray
        Reviews per course.
    top_share : float
        Share of the most-reviewed courses marked on panel d.
    """
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6))
    (top_left, top_right), (low_left, low_right) = axes

    _bars(top_left, copies["copies"].astype(str), copies["rows"] / 1e3)
    top_left.set_title("a  Copies of each distinct review row")
    top_left.set_xlabel("times the row appears in the file")
    top_left.set_ylabel("distinct rows (thousands)")

    share = 100 * ratings / ratings.sum()
    _bars(top_right, ratings.index.astype(str), share)
    top_right.set_title("b  Star ratings after deduplication")
    top_right.set_xlabel("stars")
    top_right.set_ylabel("share of reviews (%)")
    for spot, value in enumerate(share):
        top_right.annotate(f"{value:.1f}", (spot, value), ha="center",
                           va="bottom", fontsize=8, color=INK_SOFT,
                           xytext=(0, 2), textcoords="offset points")

    _bars(low_left, yearly.index.astype(str), yearly / 1e3)
    low_left.set_title("c  Reviews per year")
    low_left.set_xlabel("year of review")
    low_left.set_ylabel("reviews (thousands)")

    ordered = np.sort(course_counts)[::-1]
    cumulative = 100 * np.cumsum(ordered) / ordered.sum()
    course_share = 100 * np.arange(1, len(ordered) + 1) / len(ordered)
    low_right.plot(course_share, cumulative, color=SERIES[0])
    low_right.plot([0, 100], [0, 100], color=MUTED, linewidth=1)
    low_right.set_title("d  Concentration of reviews on courses")
    low_right.set_xlabel("courses, most reviewed first (%)")
    low_right.set_ylabel("cumulative share of reviews (%)")
    top_count = int(np.ceil(top_share * len(ordered)))
    held = cumulative[top_count - 1]
    low_right.scatter([100 * top_share], [held], s=36, color=SERIES[0],
                      zorder=3, edgecolor=SURFACE, linewidth=2)
    low_right.annotate(f"top {top_share:.0%} hold {held:.1f}%",
                       (100 * top_share, held),
                       xytext=(8, -14), textcoords="offset points",
                       fontsize=8.5, color=INK)
    fig.tight_layout()
    return _save(fig, "fig02_data_profile")


def shared_names(per_count, caps):
    """Names by course count and the share that review a course twice.

    Parameters
    ----------
    per_count : pandas.DataFrame
        Indexed by ``n_courses`` with columns ``names`` and
        ``repeat_share``.
    caps : dict
        Label to course-count cap, drawn as vertical lines.
    """
    fig, (left, right) = plt.subplots(1, 2, figsize=(10, 3.6))
    left.bar(per_count.index, per_count["names"], width=0.7,
             color=SERIES[0])
    left.set_yscale("log")
    left.set_title("a  Reviewer names by distinct courses")
    left.set_xlabel("distinct courses reviewed under the name")
    left.set_ylabel("names (log scale)")
    left.grid(axis="x", visible=False)

    right.plot(per_count.index, 100 * per_count["repeat_share"],
               color=SERIES[0], marker="o", markersize=4,
               markeredgecolor=SURFACE, markeredgewidth=1)
    right.set_title("b  Names that review one course twice")
    right.set_xlabel("distinct courses reviewed under the name")
    right.set_ylabel("share of names (%)")
    for axis in (left, right):
        ordered = sorted(caps.items(), key=lambda item: item[1],
                         reverse=True)
        for place, (label, cap) in enumerate(ordered):
            axis.axvline(cap + 0.5, color=MUTED, linewidth=1)
            axis.annotate(label, (cap + 0.5, 0.98 - 0.08 * place),
                          xycoords=("data", "axes fraction"), ha="left",
                          va="top", fontsize=8, color=INK_SOFT,
                          xytext=(3, 0), textcoords="offset points")
    fig.tight_layout()
    return _save(fig, "fig03_shared_names")


def history_lengths(lengths):
    """Distribution of training courses per retained learner."""
    values, counts = np.unique(lengths, return_counts=True)
    fig, axis = plt.subplots(figsize=(6.4, 3.2))
    share = 100 * counts / counts.sum()
    _bars(axis, values.astype(str), share)
    axis.set_title("Training courses per learner")
    axis.set_xlabel("courses in the training history")
    axis.set_ylabel("share of learners (%)")
    axis.annotate(f"{share[0]:.1f}%", (0, share[0]), ha="center",
                  va="bottom", fontsize=8, color=INK_SOFT,
                  xytext=(0, 2), textcoords="offset points")
    fig.tight_layout()
    return _save(fig, "fig04_history_lengths")


def rule_lift(rules, n_baskets):
    """Lift against consequent support with the lift ceiling.

    For any rule, lift cannot exceed ``N / max(n_ante, n_cons)``, so
    rules about rarely reviewed courses can reach very high lift on
    a handful of learners.
    """
    fig, axis = plt.subplots(figsize=(6.8, 4.0))
    for scope, color in (("within", SERIES[0]), ("cross", SERIES[1])):
        part = rules[rules["scope"] == scope]
        axis.scatter(part["n_cons"], part["lift"], s=12, color=color,
                     alpha=0.55, linewidth=0,
                     label=f"{scope}-institution ({len(part):,})")
    grid = np.logspace(np.log10(rules["n_cons"].min()),
                       np.log10(rules["n_cons"].max()), 100)
    axis.plot(grid, n_baskets / grid, color=MUTED, linewidth=1)
    axis.annotate("ceiling N / n(consequent)", (grid[8], n_baskets /
                  grid[8]), xytext=(6, 0), textcoords="offset points",
                  fontsize=8, color=INK_SOFT)
    axis.set_xscale("log")
    axis.set_yscale("log")
    axis.set_title("Rule lift falls as the predicted course gets common")
    axis.set_xlabel("learners who reviewed the consequent (log)")
    axis.set_ylabel("lift (log)")
    axis.legend(loc="lower left")
    fig.tight_layout()
    return _save(fig, "fig05_rule_lift")


def order_strength(orders):
    """Histogram of how one-sided the review order of each pair is."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), sharey=True)
    bins = np.linspace(0.5, 1.0, 11)
    for axis, scope, color in zip(axes, ("within", "cross"), SERIES):
        part = orders[orders["scope"] == scope]["dominant"]
        weights = np.full(len(part), 100.0 / max(len(part), 1))
        axis.hist(part, bins=bins, weights=weights, color=color,
                  rwidth=0.85)
        axis.set_title(f"{scope}-institution pairs ({len(part):,})")
        axis.set_xlabel("share of ordered learners in the main direction")
        axis.grid(axis="x", visible=False)
    axes[0].set_ylabel("share of pairs (%)")
    fig.tight_layout()
    return _save(fig, "fig06_order_strength")


def model_comparison(summary, baseline, name="fig08_model_comparison"):
    """Hit rate and NDCG with 95 percent bootstrap intervals."""
    ordered = summary.sort_values("hit_rate")
    fig, axes = plt.subplots(1, 2, figsize=(10, 0.42 * len(ordered) + 1.2),
                             sharey=True)
    positions = np.arange(len(ordered))
    colors = [MUTED if name == baseline else SERIES[0]
              for name in ordered.index]
    for axis, (metric, low, high, title) in zip(axes, (
            ("hit_rate", "hr_low", "hr_high", "Hit rate@10"),
            ("ndcg", "ndcg_low", "ndcg_high", "NDCG@10"))):
        values = ordered[metric].to_numpy()
        errors = np.vstack([values - ordered[low].to_numpy(),
                            ordered[high].to_numpy() - values])
        axis.errorbar(values, positions, xerr=errors, fmt="none",
                      ecolor=INK_SOFT, elinewidth=1, capsize=3)
        axis.scatter(values, positions, s=42, c=colors, zorder=3,
                     edgecolor=SURFACE, linewidth=2)
        for spot, value in zip(positions, values):
            axis.annotate(f"{value:.3f}", (value, spot), xytext=(7, 4),
                          textcoords="offset points", fontsize=8,
                          color=INK_SOFT)
        axis.set_title(title)
        axis.set_xlim(0, max(ordered[high].max() * 1.15, 0.05))
        axis.grid(axis="y", visible=False)
    axes[0].set_yticks(positions, ordered.index)
    fig.tight_layout()
    return _save(fig, name)


def _end_labels(axis, x_position, values, min_share=0.045):
    """Label line ends with their values without overlapping text.

    Labels start at their own values and are pushed upwards, lowest
    first, until neighbors are at least ``min_share`` of the y range
    apart.
    """
    axis.autoscale_view()
    low, high = axis.get_ylim()
    gap = min_share * (high - low)
    previous = None
    for index in np.argsort(values):
        target = values[index]
        if previous is not None and target - previous < gap:
            target = previous + gap
        previous = target
        axis.annotate(f"{values[index]:.3f}", (x_position, values[index]),
                      xytext=(x_position + 0.07, target), textcoords="data",
                      fontsize=8, color=INK_SOFT, va="center", ha="left")


def hit_rate_by_group(table, models, title, xlabel, name):
    """Hit rate of selected models across learner groups."""
    fig, axis = plt.subplots(figsize=(8.4, 3.8))
    positions = np.arange(len(table))
    palette = list(SERIES) + [MUTED]
    for model, color in zip(models, palette):
        values = table[model].to_numpy()
        axis.plot(positions, values, color=color, marker="o",
                  markersize=5, markeredgecolor=SURFACE,
                  markeredgewidth=1.5, label=model)
    _end_labels(axis, positions[-1],
                [float(table[model].iloc[-1]) for model in models])
    labels = [f"{group}\n(n={count:,})"
              for group, count in zip(table.index, table["learners"])]
    axis.set_xticks(positions, labels)
    axis.set_xlim(-0.3, len(table) - 0.4)
    axis.set_title(title)
    axis.set_xlabel(xlabel)
    axis.set_ylabel("hit rate@10")
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    return _save(fig, name)


def tuning_heatmap(grid, rank, name="fig07_tuning"):
    """Validation hit rate of implicit ALS over reg and alpha.

    Parameters
    ----------
    grid : pandas.DataFrame
        Tuning records with ``model``, ``rank``, ``reg``, ``alpha``
        and ``hit_rate``.
    rank : int
        Rank at which the reg x alpha search ran.
    """
    part = grid[(grid["model"] == "als_implicit") & (grid["rank"] == rank)]
    table = part.pivot_table(index="alpha", columns="reg",
                             values="hit_rate")
    others = grid[(grid["model"] == "als_implicit")
                  & (grid["rank"] != rank)].sort_values("rank")
    fig, (left, right) = plt.subplots(
        1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.6, 1]}
    )
    image = left.imshow(table.to_numpy(), cmap="Blues", aspect="auto",
                        vmin=np.nanmin(table.to_numpy()) * 0.95)
    left.set_xticks(np.arange(table.shape[1]),
                    [f"{value:g}" for value in table.columns])
    left.set_yticks(np.arange(table.shape[0]),
                    [f"{value:g}" for value in table.index])
    left.grid(False)
    middle = np.nanmean(table.to_numpy())
    for (row, col), value in np.ndenumerate(table.to_numpy()):
        if np.isnan(value):
            continue
        left.annotate(f"{value:.3f}", (col, row), ha="center",
                      va="center", fontsize=8,
                      color=SURFACE if value > middle else INK)
    left.set_title(f"a  Implicit ALS at rank {rank}")
    left.set_xlabel("regularization (regParam)")
    left.set_ylabel("confidence scale (alpha)")
    fig.colorbar(image, ax=left, shrink=0.85, label="validation hit rate")
    best_alpha, best_reg = others["alpha"].iloc[0], others["reg"].iloc[0]
    ranks = list(others["rank"].astype(int)) + [rank]
    values = list(others["hit_rate"]) + [table.loc[best_alpha, best_reg]]
    order = np.argsort(ranks)
    right.plot(np.array(ranks)[order], np.array(values)[order],
               color=SERIES[0], marker="o", markersize=5,
               markeredgecolor=SURFACE, markeredgewidth=1.5)
    right.set_xscale("log", base=2)
    right.set_xticks(sorted(ranks), [str(value) for value in sorted(ranks)])
    right.set_title(f"b  Rank at reg {best_reg:g}, alpha {best_alpha:g}")
    right.set_xlabel("rank (log scale)")
    right.set_ylabel("validation hit rate")
    fig.tight_layout()
    return _save(fig, name)


def rule_reliability(rules, name="fig10_rule_reliability"):
    """Share of rules passing each reliability criterion, by scope.

    Parameters
    ----------
    rules : pandas.DataFrame
        Columns ``scope`` and boolean columns ``associated``,
        ``productive``, ``stable``, ``survives_strict`` and
        ``reliable``.
    """
    criteria = [("associated", "associated\n(Fisher, vs. no\nantecedent)"),
                ("productive", "productive\n(Fisher, vs. every\nparent)"),
                ("stable", "stable in\nhalf-samples"),
                ("survives_strict", "kept at the\nstrict cut"),
                ("reliable", "productive,\nstable and kept")]
    fig, axis = plt.subplots(figsize=(9.4, 3.8))
    positions = np.arange(len(criteria))
    width = 0.36
    for offset, (scope, color) in zip((-width / 2, width / 2), (
            ("within", SERIES[0]), ("cross", SERIES[1]))):
        part = rules[rules["scope"] == scope]
        shares = [100 * part[column].mean() for column, _ in criteria]
        axis.bar(positions + offset, shares, width=width * 0.92,
                 color=color, label=f"{scope}-institution ({len(part):,})")
        for spot, share in zip(positions + offset, shares):
            axis.annotate(f"{share:.0f}", (spot, share), ha="center",
                          va="bottom", fontsize=8, color=INK_SOFT,
                          xytext=(0, 2), textcoords="offset points")
    axis.set_xticks(positions, [label for _, label in criteria])
    axis.set_ylabel("share of rules (%)")
    axis.set_ylim(0, 108)
    axis.set_title("Cross-institution rules fail the reliability checks "
                   "more often")
    axis.grid(axis="x", visible=False)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    return _save(fig, name)


def evaluation_views(views, models, name="fig11_evaluation_views"):
    """Hit rate of each model under several ways of averaging.

    Parameters
    ----------
    views : pandas.DataFrame
        Rows are models, columns are views (for example the usual
        hit rate, the group-balanced hit rate and the
        popularity-debiased hit rate).
    models : list
        Models to draw, in legend order; the last is drawn in grey.
    """
    fig, axis = plt.subplots(figsize=(8.4, 3.8))
    positions = np.arange(len(views.columns))
    palette = list(SERIES[:len(models) - 1]) + [MUTED]
    width = 0.8 / len(models)
    for spot, (model, color) in enumerate(zip(models, palette)):
        offset = (spot - (len(models) - 1) / 2) * width
        values = views.loc[model].to_numpy()
        axis.bar(positions + offset, values, width=width * 0.92,
                 color=color, label=model)
        for place, value in zip(positions + offset, values):
            axis.annotate(f"{value:.3f}", (place, value), ha="center",
                          va="bottom", fontsize=7.5, color=INK_SOFT,
                          xytext=(0, 2), textcoords="offset points")
    axis.set_xticks(positions, list(views.columns))
    axis.set_ylabel("hit rate@10")
    axis.set_title("Hit rate under learner-weighted, group-balanced and "
                   "debiased averaging")
    axis.grid(axis="x", visible=False)
    axis.legend(loc="upper left", bbox_to_anchor=(1.01, 1.0))
    fig.tight_layout()
    return _save(fig, name)


def protocol_comparison(table, models, name="fig12_protocols"):
    """Dot chart of each model's hit rate under each protocol.

    One row per protocol, one dot per model on a shared hit-rate
    axis, so the order of the models can be read along each row.
    Values are printed beside the dots, alternately above and below
    the row so that close values stay legible.

    Parameters
    ----------
    table : pandas.DataFrame
        Rows are models, columns are protocols.
    models : list
        Models to draw; the last is drawn in grey.
    """
    protocols = list(table.columns)
    fig, axis = plt.subplots(figsize=(8.4, 0.9 * len(protocols) + 1.3))
    rows = np.arange(len(protocols))[::-1]
    palette = list(SERIES[:len(models) - 1]) + [MUTED]
    shown = table.loc[models]
    for row, protocol in zip(rows, protocols):
        values = shown[protocol].to_numpy()
        axis.hlines(row, values.min(), values.max(), color=GRID,
                    linewidth=2, zorder=1)
        for place, index in enumerate(np.argsort(values)):
            offset = 9 if place % 2 == 0 else -15
            axis.annotate(f"{values[index]:.3f}", (values[index], row),
                          xytext=(0, offset), textcoords="offset points",
                          ha="center", fontsize=8, color=INK_SOFT)
    for model, color in zip(models, palette):
        axis.scatter(shown.loc[model].to_numpy(), rows[:len(protocols)],
                     s=64, color=color, edgecolor=SURFACE, linewidth=2,
                     zorder=3, label=model)
    axis.set_yticks(rows, protocols)
    axis.set_ylim(rows.min() - 0.6, rows.max() + 0.6)
    axis.grid(axis="y", visible=False)
    axis.set_xlabel("hit rate@10")
    axis.set_title("Model order under each evaluation protocol")
    axis.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2),
                ncol=len(models), handletextpad=0.3, columnspacing=1.2)
    fig.tight_layout()
    return _save(fig, name)
