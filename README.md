# MovieLens recommender

Run these commands from the repository root once per clone.

```sh
python -m pip install -r requirements.txt
git config --local core.hooksPath .githooks
python download_data.py
```

The helper downloads MovieLens Small and 32M from [GroupLens](https://grouplens.org/datasets/movielens/).
It keeps only `ratings.csv` and `movies.csv` for each dataset under `data/`.
Run it again to restore missing or empty files.

Start Jupyter from the repository root or the `notebooks/` folder.
The pre-commit hook checks that `/data/` stays in the staged `.gitignore`
and blocks tracked files under `data/`.

## Experiments

Use a fresh kernel for each notebook. Each one reads local CSVs independently.
Keep the Python modules beside the notebooks. Practical 4 benefits from several CPU cores and at least 8 GB of available RAM.
The first ALS and ranking calls compile numerical loops with Numba.

| Notebook | Data | Experiment |
| --- | --- | --- |
| [EDA](notebooks/eda.ipynb) | 32M | Coverage, degree distributions, popularity and temporal baselines |
| [Practicals 1–3](notebooks/pratical_1-3.ipynb) | Small | Double indexing, seeded random split, bias-only and factor ALS |
| [Practical 4](notebooks/pratical4.ipynb) | 32M | Chronological validation, test, full refit, recommendations and polarisation |
| [Practical 5](notebooks/pratical5.ipynb) | Small | Genre regularisation, two-dimensional embeddings and scalar posterior inference |
| [Practical 6](notebooks/pratical6.ipynb) | Small | Explicit SGD, ALS and implicit BPR ranking |
| [Practical 7](notebooks/pratical7.ipynb) | Small | Simulated recommendations, feedback logging and a user-level Welch test |

The numbering for Practical 5 groups the genre and embedding requirements with the Part 3 class exercises.
The reports from the random and chronological splits use different test examples. Compare models within the same split.

All plots render inline and overwrite their individual PDFs in [figures](figures/).
[All figures](figures.pdf) collects the current run in notebook order.
The [event log](results/simulated_feedback.csv) contains simulated activity only.
Run the test suite from the root with `python -m unittest discover -s tests`.
