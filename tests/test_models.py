import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.sparse import csr_matrix

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'notebooks'))
from als import arrays, errors, fit, load, update
from ranking import bpr


class ModelTests(unittest.TestCase):
    def setUp(self):
        self.x = csr_matrix(np.array([[5, 0, 4, 0], [0, 4, 3, 0], [2, 1, 0, 0]], dtype='float32'))

    def test_timestamp_tie(self):
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            ids = range(20, 0, -1)
            (folder / 'movies.csv').write_text('movieId,title\n' + ''.join(f'{i},Film\n' for i in ids))
            (folder / 'ratings.csv').write_text('userId,movieId,rating,timestamp\n' +
                                                ''.join(f'1,{i},4,50\n' for i in ids))
            (_, items, _, split), movies = load(folder)
            np.testing.assert_array_equal(movies.index[items[split == 2]], [19, 20])
            np.testing.assert_array_equal(movies.index[items[split == 1]], [17, 18])

    def test_equations_and_cold_start(self):
        model, _, _ = fit(self.x, k=2, epochs=3)
        U, V, a, b = model
        self.assertEqual(b[-1], 0.)
        np.testing.assert_array_equal(V[-1], 0.)
        residual = np.where(self.x.toarray() > 0, self.x.toarray()-a[:, None]-b-U@V.T, 0.)
        np.testing.assert_allclose(errors(*arrays(self.x), *model), (residual**2).sum(axis=1))
        before = U.copy()
        update(*arrays(self.x), U, V, a, b, 2., .1, 5., None)
        for j in range(len(a)):
            row = self.x[j]
            X = V[row.indices]
            y = row.data - b[row.indices]
            expected = 2*(y-X@before[j]).sum() / (2*len(y)+.1)
            self.assertAlmostEqual(a[j], expected)
            reference = np.linalg.solve(2*X.T@X+5*np.eye(2), 2*X.T@(y-expected))
            np.testing.assert_allclose(U[j], reference)

    def test_genre_system(self):
        G = np.array([[1.,0], [0,1], [.5,.5], [1,0]])
        (_, V, _, _), h, W = fit(self.x, genres=G, k=2, epochs=5)
        np.testing.assert_allclose((5*G.T@G+np.eye(2))@W, 5*G.T@V)
        self.assertTrue(h.loss.is_monotonic_decreasing)

    def test_ranking_seed(self):
        first = bpr(self.x, epochs=3)
        second = bpr(self.x, epochs=3)
        for left, right in zip(first, second):
            np.testing.assert_allclose(left, right)


if __name__ == '__main__':
    unittest.main()
