# Movie recommendations with alternating least squares

I started with a question. If I give *The Fellowship of the Ring* five stars, will the other two films come up on their own? They came first and second, even when I changed the weight of the movie bias.

[Report](report.pdf) · [Experiments](notebooks) · [Results](results) · [Figures](plots)

On MovieLens 32M, biases alone gave a test RMSE of 0.8684. Ten factors brought it down to 0.8058. Twenty factors worked better for the most active users but gave 0.8106 overall. I kept the eight factors selected on validation for the recommendation experiment.

## Notebooks

| Notebook | Experiment |
| --- | --- |
| [eda](notebooks/eda.ipynb) | Ratings, popularity, timestamps and three baselines |
| [Practicals 1–3](notebooks/pratical_1-3.ipynb) | Indexing, biases, vectors and a speed check on MovieLens Small |
| [Practical 4](notebooks/pratical4.ipynb) | Validation, training on 32M and errors by user activity |
| [Practical 5](notebooks/practical5.ipynb) | Unseen movies, genre priors and two-dimensional embeddings |
| [Recommendations](notebooks/recommendations.ipynb) | One rating, top ten films and the stability of movie vector lengths |

## Running the experiments

I used Python 3.12 on CPU. From the repository root, run

```bash
python -m pip install -r requirements.txt
python checks.py
```

Download [MovieLens Small](https://files.grouplens.org/datasets/movielens/ml-latest-small.zip) and [MovieLens 32M](https://files.grouplens.org/datasets/movielens/ml-32m.zip) from GroupLens. I used the 2018 small release with 100,836 ratings. Extract each archive under `data/` so both `data/ml-latest-small/` and `data/ml-32m/` contain `movies.csv` and `ratings.csv`.

Open the notebooks in the order above with Jupyter or VS Code. Use a fresh kernel for each large run. The last two notebooks read the validation results from Practical 4. The CSV files already contain the results of my run. The full-data fit is only used for recommendations and for examining the movie vectors.

In Colab, open the notebook from the `experiments/movielens-als` branch on GitHub. The first cell mounts Drive and clones the branch into the runtime. Keep the two extracted folders directly under `MyDrive/`. Copy any new results or model file out of the runtime before disconnecting.

## Trying a film

Run the recommendations notebook once or place a previously generated `movies.npz` beside `app.py`. From the repository root, run

```bash
streamlit run app.py
```

Choose a film and give it a rating. The app fits a new profile and excludes that film from the list. The settings change the contribution of the movie bias and the minimum number of ratings for a candidate. Scores are for ranking. They can fall outside the star scale.

## Report

The [LaTeX source](report/main.tex) uses the AIMS course template and the figures in `plots/`. To rebuild it with a LaTeX installation, run

```bash
cd report
pdflatex main.tex
bibtex main
pdflatex main.tex
pdflatex main.tex
```

The output is `report/main.pdf`. The datasets and fitted model stay outside Git.

MovieLens data and derived results, including the fitted movie parameters, are subject to the [GroupLens usage conditions](MovieLens-LICENSE.txt). See Harper and Konstan (2015), [The MovieLens Datasets](https://doi.org/10.1145/2827872).

This branch is an AI-assisted revision of the original notebooks and report. Codex helped with the implementation, experiments, checks and writing.
