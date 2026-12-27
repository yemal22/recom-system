from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data'
if not DATA.exists() and Path('/content/drive/MyDrive').exists():
    DATA = Path('/content/drive/MyDrive')

PLOTS = ROOT / 'plots'
RESULTS = ROOT / 'results'
PLOTS.mkdir(exist_ok=True)
RESULTS.mkdir(exist_ok=True)


def load_data(name='ml-32m'):
    folder = DATA / name
    types = {'userId': 'int32', 'movieId': 'int32', 'rating': 'float32',
             'timestamp': 'int64'}
    ratings = pd.read_csv(folder / 'ratings.csv', dtype=types)
    movies = pd.read_csv(folder / 'movies.csv').set_index('movieId')
    users, _ = pd.factorize(ratings.userId, sort=True)
    items, movie_ids = pd.factorize(ratings.movieId, sort=True)
    ratings['user'] = users.astype('int32')
    ratings['item'] = items.astype('int32')
    return ratings, movies.loc[movie_ids]


def time_split(ratings):
    order = np.lexsort((ratings.movieId, ratings.timestamp, ratings.user))
    counts = np.bincount(ratings.user)
    end = np.repeat(counts.cumsum(), counts)
    left = end - np.arange(len(order))
    size = np.repeat(counts // 10, counts)
    split = np.zeros(len(order), dtype='int8')
    split[order[left <= 2 * size]] = 1
    split[order[left <= size]] = 2
    return split


def triples(ratings, mask):
    return tuple(ratings[col].to_numpy()[mask] for col in ['user', 'item', 'rating'])


def by_row(rows, cols, values, n_rows):
    order = np.argsort(rows, kind='stable')
    counts = np.bincount(rows, minlength=n_rows)
    start = np.r_[0, counts.cumsum()]
    # Spread high-degree movies across workers.
    row_order = np.random.default_rng(0).permutation(n_rows)
    return start, cols[order], values[order], row_order


def index_data(data, n_users, n_items):
    users, items, values = data
    by_user = by_row(users, items, values, n_users)
    by_item = by_row(items, users, values, n_items)
    return by_user, by_item
