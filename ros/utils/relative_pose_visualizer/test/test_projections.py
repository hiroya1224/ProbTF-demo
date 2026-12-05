import os
from pathlib import Path
import runpy
import unittest

import numpy as np
import rospy

from probtf.distributions import (
    BinghamOrientation, ConditionalGaussianTranslation, TransformComponent,
    TransformDistribution, TransformDistributionStamped,
)
from probtf_ros.v2_conversions import transform_distribution_to_msg


os.environ.setdefault('MPLBACKEND', 'Agg')
viewer = runpy.run_path(str(Path(__file__).resolve().parents[1] / 'nodes/relative_pose_visualizer.py'))


class ProjectionTest(unittest.TestCase):
    def test_plane_and_axis_marginals_use_the_projected_gaussian(self):
        covariance = np.array([[4., 2., 1.], [2., 9., 0.], [1., 0., 16.]])
        group = viewer['GaussianGroup'](1., np.array([[1., 2., 3.]]), covariance)
        for axes in ((0, 1), (1, 2), (2, 0), (0,), (1,), (2,)):
            center = group.means_mm[:, axes]
            points = np.vstack((center, center + 1.))
            projected = covariance[np.ix_(axes, axes)]
            residual = points-center
            expected = np.exp(-.5 * np.sum(residual * np.linalg.solve(projected, residual.T).T, axis=1))
            expected /= np.sqrt((2.*np.pi)**len(axes) * np.linalg.det(projected))
            actual, supports = viewer['project_density']([group], axes, points)
            np.testing.assert_allclose(actual, expected)
            self.assertEqual(supports, [])

    def test_snapshot_preserves_wire_frame_time_bingham_and_mixture_mass(self):
        matrix = np.diag([0., -1000., -2000., -3000.])
        orientation = BinghamOrientation.from_parameter_matrix(matrix)
        covariance = np.diag([4., 9., 16.]) * 1e-6
        common = ConditionalGaussianTranslation(np.zeros(3), covariance, np.zeros((3, 9)))
        shifted = ConditionalGaussianTranslation(np.array([.010, 0., 0.]), covariance, np.zeros((3, 9)))
        distribution = TransformDistribution((TransformComponent('main', 3., orientation, common),
                                               TransformComponent('other', 1., orientation, shifted)))
        record = TransformDistributionStamped('parent', 'child', 0., 'edge', 'test', distribution)
        message = transform_distribution_to_msg(record)
        message.header.stamp = rospy.Time(1794275041, 978345262)
        displayed, stamp, rotations, dominant, grids, _, profiles = viewer['prepare_snapshot'](message, 48)
        self.assertEqual(stamp, message.header.stamp.to_nsec())
        self.assertEqual((displayed.parent_frame_id, displayed.child_frame_id), ('parent', 'child'))
        self.assertEqual(rotations.shape, (48, 3, 3))
        np.testing.assert_allclose(dominant.backend_parameter_matrix(), matrix, atol=1e-10)
        actual, _ = profiles[0]
        expected = (.75*np.exp(-grids[0]**2/8.) + .25*np.exp(-(grids[0]-10.)**2/8.)) / np.sqrt(8.*np.pi)
        np.testing.assert_allclose(actual, expected)

    def test_rendered_projections_use_equal_scales(self):
        from mpl_toolkits.mplot3d import proj3d

        orientation = BinghamOrientation.dirac([1., 0., 0., 0.])
        translation = ConditionalGaussianTranslation(np.zeros(3), np.diag([1., 4., 9.]), np.zeros((3, 9)))
        distribution = TransformDistribution((TransformComponent('test', 1., orientation, translation),))
        record = TransformDistributionStamped('parent', 'child', 0., 'edge', 'test', distribution)
        plot = viewer['DistributionPlot']('/test')
        try:
            plot.draw(viewer['prepare_snapshot'](transform_distribution_to_msg(record), 4))
            plot.figure.canvas.draw()
            scales = [np.diag(ax.transData.transform(np.eye(2))-ax.transData.transform([0., 0.]))
                      for ax in plot.planes]
            np.testing.assert_allclose(scales, np.full((3, 2), scales[0][0]))
            ax = plot.orientation
            points = np.vstack((np.zeros(3), np.eye(3)))
            projected = np.column_stack(proj3d.proj_transform(*points.T, ax.get_proj()))[:, :2]
            pixels = ax.transData.transform(projected)
            values = np.linalg.svd(pixels[1:]-pixels[0], compute_uv=False)
            np.testing.assert_allclose(values[0], values[1])
        finally:
            viewer['plt'].close(plot.figure)

    def test_singular_covariance_has_line_support_without_added_variance(self):
        group = viewer['GaussianGroup'](1., np.array([[3., 4., 5.]]), np.diag([1., 0., 2.]))
        density, [(center, offset)] = viewer['project_density']([group], (0, 1), np.array([[3., 4.]]))
        np.testing.assert_equal(density, 0.)
        np.testing.assert_equal(center, [[3., 4.]])
        np.testing.assert_equal(np.abs(offset), [3., 0.])


if __name__ == '__main__':
    unittest.main()
