from dataclasses import replace

import numpy as np
import pytest

from probtf.bingham import (
    bingham_fourth_moment, rotation_first_moment, rotation_vector_second_moment,
)
from probtf.distributions import (BinghamOrientation, ConditionalGaussianTranslation,
    TransformComponent, TransformDistribution, TransformDistributionStamped)
from probtf.geometry import (axis_angle_to_quat, quat_left_matrix, quat_right_matrix, quat_to_rotmat,
    rotation_action_matrix)

from probtf.graph import DependencyUnresolvedError, ProbTfGraph
from probtf.kernels.closure import close_forward_path
from probtf.probability.moments import quaternion_rotation_moments
from probtf.provenance import ComponentProvenance, TransformProvenance


def record(parent, child, position, orientation, covariance=None, coupling=None):
    translation = ConditionalGaussianTranslation(position,
        np.zeros((3, 3)) if covariance is None else covariance,
        np.zeros((3, 9)) if coupling is None else coupling)
    component = TransformComponent(child, 1., orientation, translation)
    return TransformDistributionStamped(parent, child, 2., parent+'__'+child,
        'test', TransformDistribution((component,)))


def close(records, target, source, stamp=2.):
    graph = ProbTfGraph()
    for item in records:
        graph.insert(item)
    path = graph.lookup_path(target, source, stamp)
    return close_forward_path(path, graph.resolved_records(path), 50)


def test_root_relative_pose_composes_in_child_to_parent_order():
    camera_quaternion = axis_angle_to_quat((0., 0., 1.), np.pi/2)
    camera = record('world', 'optical', (1., 2., 3.), BinghamOrientation.dirac(camera_quaternion))
    covariance = np.diag([.01, .02, .04])
    parameter = np.diag([0., -60., -40., -20.])
    target = record('optical', 'bottle', (0., 1., 2.),
                    BinghamOrientation.from_parameter_matrix(parameter), covariance)
    propagated = close((target, camera), 'world', target.child_frame_id)
    component, = propagated.distribution.components
    assert (propagated.parent_frame_id, propagated.child_frame_id, propagated.stamp) == ('world', 'bottle', 2.)
    assert not propagated.is_static
    np.testing.assert_allclose(component.translation.mean_at_reference, (0., 2., 5.), atol=1e-10)
    rotation = quat_to_rotmat(camera_quaternion)
    np.testing.assert_allclose(component.translation.residual_covariance, rotation @ covariance @ rotation.T)
    left = quat_left_matrix(camera_quaternion)
    expected = BinghamOrientation.from_parameter_matrix(left @ parameter @ left.T)
    np.testing.assert_allclose(component.orientation.shape_matrix, expected.shape_matrix, atol=1e-12)


def test_camera_uncertainty_preserves_axial_symmetry_and_position_coupling():
    direction = np.array([1., -2., 3.])/np.sqrt(14.)
    turn = quat_right_matrix(np.r_[0., direction])
    parameter = np.diag([0., -300., -700., -200.])
    parameter = (parameter+turn.T @ parameter @ turn)/2
    position_optical = np.array([.2, .3, .4])
    covariance = .01 * np.eye(3)
    camera_orientation = BinghamOrientation.from_parameter_matrix(np.diag([0., -60., -100., -80.]))
    camera = record('world', 'optical', -position_optical, camera_orientation,
                    covariance, -rotation_action_matrix(position_optical))
    target = record('optical', 'object', position_optical, BinghamOrientation.from_parameter_matrix(parameter))
    propagated = close((target, camera), 'world', target.child_frame_id)
    component, = propagated.distribution.components
    a = component.orientation.backend_parameter_matrix()
    np.testing.assert_allclose(turn.T @ a @ turn, a, atol=1e-8)
    assert np.ptp(np.linalg.eigvalsh(a)) > 1.
    # The camera center and its rotated observation cancel exactly in this setup.
    np.testing.assert_allclose(component.translation.mean_at_reference, np.zeros(3), atol=1e-12)
    np.testing.assert_allclose(component.translation.residual_covariance, covariance, atol=1e-12)


def test_closure_preserves_mixture_branches_and_resolved_path_lineage():
    identity = BinghamOrientation.dirac((1., 0., 0., 0.))
    pitch, roll, mount = (
        record(parent, child, (0., 0., 0.), identity)
        for parent, child in [('world', 'pitch'), ('pitch', 'roll'), ('pitch', 'optical')])
    first, = mount.distribution.components
    second = replace(first, component_id='other', raw_weight=3.,
                     translation=replace(first.translation, mean_at_reference=[0., 1., 0.]),
                     provenance=ComponentProvenance(derived_from_edge_ids=('mount_measurement',)))
    mount = replace(mount, distribution=TransformDistribution((first, second)))
    projected = close((roll, mount, pitch), 'world', 'optical')
    assert projected.provenance.derived_from_edge_ids == (pitch.edge_id, mount.edge_id, 'mount_measurement')
    np.testing.assert_array_equal([c.raw_weight for c in projected.distribution.components], [.25, .75])
    np.testing.assert_array_equal(
        [c.translation.mean_at_reference for c in projected.distribution.components],
        [[0., 0., 0.], [0., 1., 0.]])

    dependent = replace(mount, provenance=TransformProvenance(derived_from_edge_ids=(pitch.edge_id,)))
    with pytest.raises(DependencyUnresolvedError, match=pitch.edge_id):
        close((pitch, dependent), 'world', 'optical')
    with pytest.raises(ValueError, match='requires a forward path'):
        close((pitch, mount), 'optical', 'world')


def test_native_joint_rotation_moments_match_the_fourth_moment_reference():
    reference = axis_angle_to_quat([1., -2., 3.], .8)
    action = quat_left_matrix(reference)
    parameter = action @ np.diag([0., -300., -700., -200.]) @ action.T
    orientation = BinghamOrientation.from_parameter_matrix(parameter, reference)

    steps = 50
    second, mean, covariance = quaternion_rotation_moments(orientation, steps)
    fourth = bingham_fourth_moment(orientation.backend_parameter_matrix(), steps)
    expected_second = np.einsum("abjj->ab", fourth)
    expected_mean = rotation_first_moment(expected_second).ravel(order="F")
    expected_covariance = rotation_vector_second_moment(fourth) - np.outer(expected_mean, expected_mean)
    np.testing.assert_allclose(second, expected_second, atol=1e-13)
    np.testing.assert_allclose(mean, expected_mean, atol=1e-13)
    np.testing.assert_allclose(covariance, expected_covariance, atol=1e-13)
