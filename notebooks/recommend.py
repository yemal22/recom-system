import numpy as np
import pandas as pd


def new_user(items, ratings, V, bi, lda, tau, gamma=0.1):
    Vm = V[items]
    r = np.asarray(ratings) - bi[items]
    u = np.zeros(V.shape[1])
    A = lda * Vm.T @ Vm + tau * np.eye(len(u))
    for _ in range(10):
        b = lda * (r - Vm @ u).sum() / (lda * len(items) + gamma)
        u = np.linalg.solve(A, lda * Vm.T @ (r - b))
    return u


def recommend(model, movie_ids, ratings, weight=0.05, minimum=100, top=10):
    ids, V, bi = model['ids'], model['V'], model['bi']
    items = pd.Index(ids).get_indexer(movie_ids)
    if len(items) == 0 or len(items) != len(ratings) or (items < 0).any():
        raise ValueError('Each known movie needs one rating.')
    u = new_user(items, ratings, V, bi, float(model['lda']), float(model['tau']))
    scores = V @ u + weight * bi
    keep = model['count'] >= minimum
    keep[items] = False
    candidates = np.flatnonzero(keep)
    best = candidates[np.argsort(-scores[candidates])[:top]]
    return pd.DataFrame({'movieId': ids[best], 'title': model['titles'][best],
                         'ratings': model['count'][best], 'score': scores[best]})
