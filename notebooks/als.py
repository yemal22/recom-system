from time import perf_counter

import numpy as np
import pandas as pd
from numba import njit, prange
from threadpoolctl import threadpool_limits


@njit(parallel=True, fastmath=True, cache=True)
def update(start, indices, values, order, U, V, bu, bi, prior, lda, gamma, tau):
    K = U.shape[1]
    for t in prange(len(U)):
        m = order[t]
        first, last = start[m], start[m + 1]
        total = 0.0
        for p in range(first, last):
            n = indices[p]
            residual = values[p] - bi[n]
            for k in range(K):
                residual -= U[m, k] * V[n, k]
            total += residual
        bu[m] = lda * total / (lda * (last - first) + gamma)

        if K == 0:
            continue
        if last == first:
            U[m] = prior[m]
            continue
        A = tau * np.eye(K)
        b = tau * prior[m]
        for p in range(first, last):
            n = indices[p]
            r = values[p] - bu[m] - bi[n]
            for k in range(K):
                v = lda * V[n, k]
                b[k] += v * r
                for j in range(K):
                    A[k, j] += v * V[n, j]
        U[m] = np.linalg.solve(A, b)


@njit(parallel=True, fastmath=True, cache=True)
def predict(users, items, model):
    U, V, bu, bi = model
    pred = np.empty(len(users))
    for p in prange(len(users)):
        m, n = users[p], items[p]
        score = bu[m] + bi[n]
        for k in range(U.shape[1]):
            score += U[m, k] * V[n, k]
        pred[p] = score
    return pred


def rmse(data, model):
    u, i, r = data
    pred = predict(u, i, model)
    return np.sqrt(np.mean((r - pred)**2))


def initialise(n_users, n_items, K, seed=0):
    rng = np.random.default_rng(seed)
    U = rng.normal(0, 0.1, (n_users, K))
    V = rng.normal(0, 0.1, (n_items, K))
    return U, V, np.zeros(n_users), np.zeros(n_items)


def train(index, data, K=10, iterations=10, lda=1., gamma=0.1, tau=5.,
          valid=None, genres=None, seed=0):
    by_user, by_item = index
    model = initialise(len(by_user[0]) - 1, len(by_item[0]) - 1, K, seed)
    U, V, bu, bi = model
    user_prior, item_prior = np.zeros_like(U), np.zeros_like(V)
    F = np.zeros((0, K))
    if genres is not None:
        rated = np.diff(by_item[0]) > 0
        X = genres[rated]
        G = X.T @ X + np.eye(X.shape[1])

    history = []
    with threadpool_limits(limits=1, user_api='blas'):
        for step in range(1, iterations + 1):
            start = perf_counter()
            update(*by_user, U, V, bu, bi, user_prior, lda, gamma, tau)
            update(*by_item, V, U, bi, bu, item_prior, lda, gamma, tau)
            if genres is not None:
                F = np.linalg.solve(G, X.T @ V[rated])
                item_prior = genres @ F
                V[~rated] = item_prior[~rated]

            elapsed = perf_counter() - start
            error = rmse(data, model)
            penalty = (U**2).sum() + ((V - item_prior)**2).sum() + (F**2).sum()
            loss = (lda * len(data[2]) * error**2 + tau * penalty
                    + gamma * (bu @ bu + bi @ bi)) / 2
            row = dict(step=step, train=error, loss=loss, seconds=elapsed)
            if valid is not None:
                row['valid'] = rmse(valid, model)
            history.append(row)

    history = pd.DataFrame(history)
    assert np.isfinite(history.loss).all()
    assert (history.loss.diff().dropna() <= 1e-7 * history.loss.iloc[0]).all()
    return model, history, F
