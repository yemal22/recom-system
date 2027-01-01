import numpy as np
from numba import njit
from als import arrays, errors


@njit(cache=True)
def bpr_epoch(ptr, idx, order, users, U, V, b, lr, reg, seed):
    np.random.seed(seed)
    loss = 0.
    for p in order:
        u, i = users[p], idx[p]
        seen = idx[ptr[u]:ptr[u+1]]
        while True:
            j = np.random.randint(len(V))
            pos = np.searchsorted(seen, j)
            if pos == len(seen) or seen[pos] != j:
                break
        diff = V[i] - V[j]
        margin = U[u] @ diff + b[i] - b[j]
        loss += np.logaddexp(0., -margin)
        grad = 1. / (1. + np.exp(margin))
        V[i] += lr * (grad * U[u] - reg * V[i])
        V[j] += lr * (-grad * U[u] - reg * V[j])
        U[u] += lr * (grad * diff - reg * U[u])
        b[i] += lr * (grad - reg * b[i])
        b[j] += lr * (-grad - reg * b[j])
    return loss / len(order)


def bpr(positive, k=20, epochs=35, lr=.05, reg=.01, seed=42):
    rng = np.random.default_rng(seed)
    positive.sort_indices()
    n, m = positive.shape
    counts = np.diff(positive.indptr)
    assert counts.max() < m
    users = np.repeat(np.arange(n), counts)
    U = rng.normal(0, .1, (n, k))
    V = rng.normal(0, .1, (m, k))
    b = np.zeros(m)
    loss = []
    for epoch in range(epochs):
        order = rng.permutation(positive.nnz)
        loss.append(bpr_epoch(positive.indptr, positive.indices, order, users,
                              U, V, b, lr, reg, seed+epoch))
    return U, V, b, loss


@njit(cache=True)
def sgd_epoch(users, items, values, order, U, V, a, b, lr, reg):
    for p in order:
        u, i = users[p], items[p]
        e = values[p] - a[u] - b[i] - U[u] @ V[i]
        a[u] += lr * (e - reg * a[u])
        b[i] += lr * (e - reg * b[i])
        old = U[u].copy()
        U[u] += lr * (e * V[i] - reg * U[u])
        V[i] += lr * (e * old - reg * V[i])


def sgd(train, valid, k=10, epochs=15, lr=.01, reg=.025, seed=42):
    rng = np.random.default_rng(seed)
    n, m = train.shape
    U = rng.normal(0, .1, (n, k))
    V = rng.normal(0, .1, (m, k))
    V[train.getnnz(axis=0) == 0] = 0
    model = U, V, np.full(n, float(train.data.mean())), np.zeros(m)
    users = np.repeat(np.arange(n), np.diff(train.indptr))
    history = []
    for _ in range(epochs):
        order = rng.permutation(train.nnz)
        sgd_epoch(users, train.indices, train.data, order, *model, lr, reg)
        history.append([np.sqrt(errors(*arrays(x), *model).sum()/x.nnz) for x in (train, valid)])
    return model, np.array(history)
