# BDCC Lab 1: Predicting the Next Coursera Course from Co-Reviews

Pattern mining and recommender evaluation in Spark on a public log of
Coursera course reviews. The study asks whether the courses that learners
review together can predict the next course a learner takes, and how far
those patterns hold up under stricter tests.

The full report, with methods, figures and references, is in `main.ipynb`.
`main.html` is a static copy that opens in any browser.

This is the version submitted for the course. The project continues, with
stricter evaluation and statistics, in
[coursera-next-course-recommender](https://github.com/wafvocal/coursera-next-course-recommender).

## Findings

After duplicate rows and 5,828 reviewer names shared by several people are
removed, 71,802 learners remain. Each learner's latest review is held out,
settings are tuned on 20% of the learners, and every model produces a
top-10 list for the other 57,290.

| Model | Hit rate@10 | NDCG@10 |
|---|---|---|
| Association rules (tuned) | 0.355 | 0.232 |
| Item-based CF, implicit | 0.343 | 0.238 |
| Implicit ALS | 0.326 | 0.222 |
| Popularity | 0.161 | 0.079 |

- Rules within one institution are strong and ordered, and the most frequent
  paths are published specializations. Rules across institutions are weak:
  11 of 829 pass the significance, stability and stricter-identity tests.
- Association rules find the held-out course most often, but item-based CF
  ranks it higher and covers 99.8% of the catalog against 44.8%.
- The lead of the rules rests on popular courses. On test samples drawn
  against popularity they lose half of their hit rate and item-based CF
  comes first.

Hit rates carry 95% bootstrap intervals in the notebook (Table 19), and the
gaps between models are checked with paired randomization tests.

## What is in the repository

| Path | What it is |
|---|---|
| `main.ipynb` | The report notebook. Run it top to bottom. |
| `main.html` | The executed notebook exported to HTML. |
| `nextcourse/` | Supporting code: Spark preparation and splits, FP-Growth and PrefixSpan, the six recommenders, metrics and tests, checks, figures. Every setting is in `nextcourse/config.py`. |
| `figures/` | Figures saved by the notebook, plus `fig01_pipeline.png`, the pipeline diagram shown as Figure 1. |
| `requirements.txt` | Package versions of the reported run. |

No data is stored in the repository. The notebook reads
`Coursera_reviews.csv` and `Coursera_courses.csv` from
`/mnt/data/public/coursera-reviews` on Jojie and writes its staged Parquet
tables and ALS checkpoints to a private temporary folder, which the last
cell deletes.

## Running it

On Jojie:

1. Open `main.ipynb` from this folder (the notebook imports `nextcourse/`
   from the same folder).
2. Run **Kernel → Restart Kernel and Run All Cells**.

The reported run took 17.7 minutes on a 32-core server with Spark in local
mode. About half of that is ALS tuning and the retuning on the time split.

Elsewhere, install the packages in `requirements.txt` (PySpark also needs a
Java runtime) and point the code at your copy of the data with environment
variables:

| Variable | Default |
|---|---|
| `NEXTCOURSE_DATA` | `/mnt/data/public/coursera-reviews` |
| `NEXTCOURSE_MASTER` | `local[*]` |
| `NEXTCOURSE_WORK` | a new folder in the system temp directory |

Seeds in `config.py` fix the splits, tuning group and resampling. ALS
factors depend on how many blocks Spark uses, so ALS results can move
slightly on a machine with a different default parallelism.

## Checking the code style

```bash
python -m pycodestyle --max-line-length=79 nextcourse/*.py
python -m pyflakes nextcourse/*.py
```
