import unittest
import warnings

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from visualization import plot_joint_features


class JointFeaturePlotTests(unittest.TestCase):
    def tearDown(self):
        plt.close('all')

    def test_threshold_panels_and_grouped_points(self):
        rng = np.random.default_rng(42)
        df = pd.DataFrame({
            'x': rng.normal(size=120),
            'y': rng.normal(size=120),
            'category': np.tile([0, 1], 60),
            'row': np.tile([0, 0, 1, 1], 30),
            'column': np.tile([0, 1, 0, 1], 30),
        })
        fig, axes = plot_joint_features(
            df, 'x', 'y', 'category', row_col='row', threshold_row=0.5,
            col_col='column', threshold_col=[0, 1, 2], sample_size=None, quantile=1,
        )
        self.assertEqual(axes.shape, (2, 2))
        for ax in axes.flat:
            self.assertEqual(len(ax.collections[0].get_offsets()), 30)
            self.assertEqual(ax.get_legend().get_title().get_text(), 'category')
        fig.canvas.draw()

    def test_sparse_group_warns_and_preserves_figure(self):
        df = pd.DataFrame({'x': [1.0], 'y': [2.0], 'category': ['a']})
        with self.assertWarnsRegex(UserWarning, 'Joint KDE omitted'):
            fig, axes = plot_joint_features(df, 'x', 'y', 'category', quantile=1)
        self.assertEqual(len(axes[0, 0].collections[0].get_offsets()), 1)
        fig.canvas.draw()
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', UserWarning)
            other, _ = plot_joint_features(df, 'x', 'y', 'category', quantile=1)
        self.assertIsNot(fig, other)
        self.assertEqual(len(axes[0, 0].collections[0].get_offsets()), 1)

    def test_sampling_is_per_group(self):
        rng = np.random.default_rng(7)
        df = pd.DataFrame({
            'x': rng.normal(size=50),
            'y': rng.normal(size=50),
            'category': ['a'] * 40 + ['b'] * 10,
        })
        _, axes = plot_joint_features(df, 'x', 'y', 'category', sample_size=5, quantile=1)
        actual = np.asarray(axes[0, 0].collections[0].get_offsets())
        expected = pd.concat([
            group.sample(n=5, random_state=42)
            for _, group in df.groupby('category', sort=False)
        ])[['x', 'y']].to_numpy()
        np.testing.assert_allclose(actual, expected)

    def test_plot_without_grouping(self):
        rng = np.random.default_rng(12)
        df = pd.DataFrame({
            'x': rng.normal(size=40),
            'y': rng.normal(size=40),
            'unused_category': np.tile(['a', 'b'], 20),
        })
        _, axes = plot_joint_features(
            df, 'x', 'y', None, sample_size=10, quantile=1,
        )
        self.assertEqual(len(axes[0, 0].collections[0].get_offsets()), 10)
        self.assertIsNone(axes[0, 0].get_legend())

    def test_invalid_thresholds_are_rejected(self):
        df = pd.DataFrame({'x': [1], 'y': [2], 'category': ['a'], 'column': [0]})
        with self.assertRaisesRegex(ValueError, 'provided together'):
            plot_joint_features(df, 'x', 'y', 'category', row_col='x')
        with self.assertRaisesRegex(ValueError, 'increasing edges'):
            plot_joint_features(df, 'x', 'y', 'category', col_col='column', threshold_col=[1, 0])


if __name__ == '__main__':
    unittest.main()
