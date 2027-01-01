# MovieLens recommender

Run these commands from the repository root once per clone.

```sh
git config --local core.hooksPath .githooks
python download_data.py
```

The helper downloads MovieLens Small and 32M from [GroupLens](https://grouplens.org/datasets/movielens/).
It keeps only `ratings.csv` and `movies.csv` for each dataset under `data/`.
Run it again to restore missing or empty files.

Start Jupyter from the repository root or the `notebooks/` folder.
The pre-commit hook checks that `/data/` stays in the staged `.gitignore`
and blocks tracked files under `data/`.
