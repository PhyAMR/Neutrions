import unittest

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization import plot_pair_feature_excess


class PairFeatureExcessTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_subtracts_off_time_counts_scaled_by_window_count(self):
        on_pairs = pd.DataFrame({
            'E_1': [0.1, 0.9, 0.1],
            'E_2': [0.1, 0.1, 0.9],
        })
        off_pairs = pd.DataFrame({
            'E_1': [0.1, 0.1],
            'E_2': [0.1, 0.1],
        })

        ax = plot_pair_feature_excess(
            on_pairs, off_pairs, n_off_windows=2, bins=2
        )
        excess = np.asarray(ax.collections[0].get_array()).reshape(2, 2)
        np.testing.assert_array_equal(excess, [[0, 1], [1, 0]])
        ax.figure.canvas.draw()

    def test_zero_excess_renders(self):
        pairs = pd.DataFrame({'E_1': [1.0, 1.0], 'E_2': [2.0, 2.0]})
        ax = plot_pair_feature_excess(pairs, pairs, n_off_windows=1, bins=1)
        np.testing.assert_array_equal(ax.collections[0].get_array(), [[0]])
        ax.figure.canvas.draw()

    def test_validates_inputs(self):
        pairs = pd.DataFrame({'E_1': [1.0], 'E_2': [2.0]})
        with self.assertRaisesRegex(ValueError, 'positive integer'):
            plot_pair_feature_excess(pairs, pairs, n_off_windows=0)
        with self.assertRaisesRegex(KeyError, 'missing required columns'):
            plot_pair_feature_excess(pairs, pd.DataFrame({'E_1': [1.0]}), n_off_windows=1)


if __name__ == '__main__':
    unittest.main()
