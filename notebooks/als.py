import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from numba import njit, prange


def load(folder):
    df = pd.read_csv(folder / 'ratings.csv', dtype={'rating': 'float32', 'timestamp': 'int32',
                                                   'userId': 'int32', 'movieId': 'int32'})
    movies = pd.read_csv(folder / 'movies.csv').set_index('movieId')
    df.sort_values(['userId', 'timestamp', 'movieId'], inplace=True, ignore_index=True)
    u, users = pd.factorize(df.userId, sort=True)
    i, ids = pd.factorize(df.movieId, sort=True)
    ends = np.bincount(u).cumsum()
    left = ends[u] - np.arange(len(df))
    block = np.diff(np.r_[0, ends])[u] // 10
    split = (left <= block).astype('int8') * 2
    split[(left > block) & (left <= 2 * block)] = 1
    return (u.astype('int32'), i.astype('int32'), df.rating.to_numpy(), split), movies.loc[ids]


def matrix(data, mask):
    u, i, r, _ = data
    return csr_matrix((r[mask], (u[mask], i[mask])), shape=(int(u.max())+1, int(i.max())+1))


@njit(parallel=True, cache=True)
def update(ptr, idx, values, U, V, a, b, lda, gamma, tau, prior):
    k = U.shape[1]
    for m in prange(len(a)):
        start, end = ptr[m], ptr[m+1]
        A = np.zeros((k, k))
        rhs = np.zeros(k)
        total = 0.
        for p in range(start, end):
            j = idx[p]
            residual = values[p] - b[j]
            for t in range(k):
                residual -= U[m, t] * V[j, t]
            total += residual
        a[m] = lda * total / (lda * (end - start) + gamma)
        for p in range(start, end):
            j = idx[p]
            r = values[p] - a[m] - b[j]
            for t in range(k):
                v = V[j, t]
                rhs[t] += v * r
                for q in range(t+1):
                    A[t, q] += v * V[j, q]
        for t in range(k):
            A[t, t] += tau / lda
            if prior is not None:
                rhs[t] += tau / lda * prior[m, t]
            for q in range(t):
                A[q, t] = A[t, q]
        U[m] = np.linalg.solve(A, rhs)


@njit(parallel=True, cache=True)
def errors(ptr, idx, values, U, V, a, b):
    se = np.zeros(len(a))
    for m in prange(len(a)):
        for p in range(ptr[m], ptr[m+1]):
            j = idx[p]
            r = values[p] - a[m] - b[j]
            for t in range(U.shape[1]):
                r -= U[m, t] * V[j, t]
            se[m] += r*r
    return se


def arrays(x):
    return x.indptr, x.indices, x.data


def fit(train, valid=None, k=10, lda=1., gamma=.1, tau=5., epochs=10, genres=None, seed=0):
    rng = np.random.default_rng(seed)
    n, m = train.shape
    U = rng.normal(0, .1, (n, k))
    V = rng.normal(0, .1, (m, k))
    a, b = np.zeros(n), np.zeros(m)
    model = U, V, a, b
    items = train.T.tocsr()
    prior = W = None
    if genres is not None:
        prior = np.zeros_like(V)
        gram = tau * genres.T @ genres + np.eye(genres.shape[1])
    history = []
    for epoch in range(1, epochs+1):
        update(*arrays(train), U, V, a, b, lda, gamma, tau, None)
        update(*arrays(items), V, U, b, a, lda, gamma, tau, prior)
        penalty = gamma * (a @ a + b @ b) + tau * np.sum(U**2)
        if genres is None:
            penalty += tau * np.sum(V**2)
        else:
            W = np.linalg.solve(gram, tau * genres.T @ V)
            prior = genres @ W
            penalty += tau * np.sum((V - prior)**2) + np.sum(W**2)
        se = errors(*arrays(train), *model).sum()
        row = dict(epoch=epoch, loss=(lda*se + penalty)/2, train=np.sqrt(se/train.nnz))
        if valid is not None:
            row['validation'] = np.sqrt(errors(*arrays(valid), *model).sum()/valid.nnz)
        history.append(row)
    hist = pd.DataFrame(history).set_index('epoch')
    assert (hist.loss.diff().dropna() <= 1e-6).all()
    return model, hist, W
