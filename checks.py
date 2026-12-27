import numpy as np
import pandas as pd

from notebooks.als import train
from notebooks.ratings import index_data, time_split
from notebooks.recommend import recommend

rows = pd.DataFrame({'user': np.repeat([0, 1], 20), 'timestamp': 1,
                     'movieId': np.tile(np.arange(20)[::-1], 2)})
split = time_split(rows)
assert np.array_equal(np.bincount(split), [32, 4, 4])
assert set(rows.movieId[split == 2]) == {18, 19}

data = (np.array([0, 0, 1, 1]), np.array([0, 1, 0, 2]), np.array([4., 1., 2., 5.]))
index = index_data(data, 2, 4)
X = np.array([[1., 0.], [0., 1.], [1., 0.], [1., 0.]])
for features in [None, X]:
    (U, V, bu, bi), h, F = train(index, data, K=2, genres=features, iterations=4)
    assert bi[-1] == 0
    assert np.allclose(V[-1], 0 if features is None else X[-1] @ F)
    assert h.loss.is_monotonic_decreasing
    u, i, r = data
    error = r - bu[u] - bi[i] - (U[u] * V[i]).sum(axis=1)
    prior = 0 if features is None else X @ F
    penalty = (U**2).sum() + ((V - prior)**2).sum() + (F**2).sum()
    loss = (error @ error + 0.1 * (bu @ bu + bi @ bi) + 5 * penalty) / 2
    np.testing.assert_allclose(h.loss.iloc[-1], loss)

model = dict(ids=np.arange(4), V=V, bi=bi, titles=np.array(list('ABCD')),
             count=np.array([2, 1, 1, 0]), lda=1., tau=5.)
result = recommend(model, [0], [5.], minimum=1)
assert set(result.movieId) == {1, 2}
assert result.score.is_monotonic_decreasing
print('Checks passed')
