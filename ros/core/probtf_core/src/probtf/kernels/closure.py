"""Offline Gaussian/Bingham projection of an independent forward path."""

from dataclasses import dataclass
from itertools import product
from typing import Optional

import numpy as np

from probtf.bingham import match_bingham_to_second_moment, quaternion_product_second_moment
from probtf.distributions import (
    BinghamOrientation,
    ConditionalGaussianTranslation,
    OrientationKind,
    TransformComponent,
    TransformDistribution,
    TransformDistributionStamped,
)
from probtf.geometry import (
    quat_left_matrix,
    quat_mul,
    quat_right_matrix,
    rotation_action_matrix,
    rotation_vector_from_quaternion,
)
from probtf.graph import DependencyUnresolvedError
from probtf.kernels.factory import kernel_from_path
from probtf.kernels.forward import ForwardEdgeKernel
from probtf.kernels.mixture import MixtureTransformKernel
from probtf.probability.moments import (
    PointMomentSummary,
    RotationVectorMoments,
    expected_rotated_covariance,
    quaternion_rotation_moments,
)
from probtf.provenance import ApproximationInfo, ApproximationKind, TransformProvenance


METHOD = 'independent_pose_propagation'
APPROXIMATION = ApproximationInfo(kind=ApproximationKind.BINGHAM_CLOSURE, lossy=True,
    source=METHOD, detail='Independent input edges. Quaternion second-moment Bingham closure '
    'and Gaussian regression of position on the composed rotation.')


@dataclass(frozen=True)
class _PoseMoments:
    quaternion_second: np.ndarray
    rotation: RotationVectorMoments
    position: PointMomentSummary
    position_rotation_covariance: np.ndarray
    exact_orientation: Optional[BinghamOrientation]


def _orientation_moments(orientation, steps):
    second, mean, covariance = quaternion_rotation_moments(orientation, steps)
    rotation = RotationVectorMoments(mean.reshape(3, 3, order='F'), mean,
                                     covariance + np.outer(mean, mean))
    return second, rotation, covariance


def _component_moments(component, steps):
    second, rotation, covariance = _orientation_moments(component.orientation, steps)
    translation = component.translation
    slope = translation.rotation_coupling
    reference = rotation_vector_from_quaternion(component.orientation.reference_quaternion_wxyz)
    cross = slope @ covariance
    position = PointMomentSummary(
        translation.mean_at_reference + slope @ (rotation.mean_vector-reference),
        translation.residual_covariance + cross @ slope.T)
    return _PoseMoments(second, rotation, position, cross, component.orientation)


def _exact_orientation_product(left, right):
    if any(item is not None and item.kind is OrientationKind.UNIFORM for item in (left, right)):
        return BinghamOrientation.uniform()
    if left is None or right is None:
        return None
    reference = quat_mul(left.reference_quaternion_wxyz, right.reference_quaternion_wxyz)
    if left.kind is OrientationKind.DIRAC and right.kind is OrientationKind.DIRAC:
        return BinghamOrientation.dirac(reference)
    if left.kind is OrientationKind.DIRAC:
        action = quat_left_matrix(left.mode_wxyz)
        orientation = right
    elif right.kind is OrientationKind.DIRAC:
        action = quat_right_matrix(right.mode_wxyz)
        orientation = left
    else:
        return None
    return BinghamOrientation(orientation.kind, orientation.inverse_concentration,
                              action @ orientation.shape_matrix @ action.T, reference)


def _compose_moments(left, right):
    """Advance the joint moments for p = p_l + R_l p_r and R = R_l R_r."""
    left_rotation, right_rotation = left.rotation, right.rotation
    lr, rr = left_rotation.mean_rotation, right_rotation.mean_rotation
    left_second = left_rotation.second_vector.reshape((3,)*4, order='F')
    right_second = right_rotation.second_vector.reshape((3,)*4, order='F')
    rotation_second = np.einsum('aibj,ikjl->akbl', left_second, right_second, optimize=True)
    rotation_second = rotation_second.reshape(9, 9, order='F')
    rotation_mean = lr @ rr
    rotation_vector = rotation_mean.ravel(order='F')
    rotation = RotationVectorMoments(rotation_mean, rotation_vector, rotation_second)

    lp, rp = left.position, right.position
    mean = lp.mean + lr @ rp.mean
    left_covariance = left_rotation.second_vector - np.outer(
        left_rotation.mean_vector, left_rotation.mean_vector)
    action = rotation_action_matrix(rp.mean)
    mixed = left.position_rotation_covariance @ action.T
    covariance = (lp.covariance + expected_rotated_covariance(left_rotation, rp.covariance)
                  + action @ left_covariance @ action.T + mixed + mixed.T)
    position = PointMomentSummary(mean, covariance)

    # These contractions evaluate E[p_l R_l R_r] and E[R_l p_r R_l R_r].
    left_position_rotation = left.position_rotation_covariance + np.outer(lp.mean, left_rotation.mean_vector)
    right_position_rotation = right.position_rotation_covariance + np.outer(rp.mean, right_rotation.mean_vector)
    cross = np.einsum('abi,im->abm', left_position_rotation.reshape((3,)*3, order='F'), rr)
    cross += np.einsum('aibj,ijm->abm', left_second, right_position_rotation.reshape((3,)*3, order='F'))
    cross = cross.reshape(3, 9, order='F') - np.outer(mean, rotation_vector)

    return _PoseMoments(quaternion_product_second_moment(left.quaternion_second, right.quaternion_second),
        rotation, position, cross, _exact_orientation_product(left.exact_orientation, right.exact_orientation))


def _project_orientation(moment, steps):
    values, basis = np.linalg.eigh(moment)
    # The core moment fit uses this concentration estimate only as a starting value.
    initial = .5 / values[-1] - .5 / np.maximum(values, np.finfo(float).eps)
    parameter = match_bingham_to_second_moment(moment, steps, initial_eigenvalues=initial)
    fitted = np.diag(basis.T @ parameter @ basis).copy()
    # The moment fit in log gaps can split exactly repeated eigenvalues.
    # Average each repeated eigenspace so projection respects input symmetries.
    cuts = np.flatnonzero(np.diff(values) > 64 * np.finfo(float).eps) + 1
    for group in np.split(np.arange(4), cuts):
        fitted[group] = np.mean(fitted[group])
    return BinghamOrientation.from_parameter_matrix((basis * fitted) @ basis.T)


def _close_component(moments, component_id, weight, steps):
    orientation = moments.exact_orientation
    if orientation is None:
        orientation = _project_orientation(moments.quaternion_second, steps)
    _, rotation, covariance = _orientation_moments(orientation, steps)
    variances, basis = np.linalg.eigh(covariance)
    resolved = variances > 64 * np.finfo(float).eps
    axes = basis[:, resolved]
    slope = ((moments.position_rotation_covariance @ axes) / variances[resolved]) @ axes.T
    residual = moments.position.covariance - slope @ covariance @ slope.T
    # If the fitted rotation's fourth moment conflicts with the cross-covariance,
    # keeping the positive part only adds variance to the position marginal.
    values, directions = np.linalg.eigh((residual+residual.T)/2)
    residual = (directions * np.maximum(values, 0.)) @ directions.T
    reference = rotation_vector_from_quaternion(orientation.reference_quaternion_wxyz)
    position = moments.position.mean + slope @ (reference-rotation.mean_vector)
    return TransformComponent(component_id, weight, orientation,
        ConditionalGaussianTranslation(position, residual, slope), approximation=APPROXIMATION)


def close_forward_path(path, records, integration_steps):
    """Project a resolved independent forward path, preserving every mixture branch.

    Fit the orientation to the quaternion second moment and regress translation
    on the composed rotation entries. The derived law carries the approximation
    and input dependencies for offline analysis and publication.
    """
    kernel = kernel_from_path(path, records)
    repeated = kernel.repeated_dependency_ids()
    if repeated:
        raise DependencyUnresolvedError(repeated)
    if not kernel.kernels:
        raise ValueError("Bingham closure requires a nonempty path.")
    # The moment formulas use parent-to-child edge order for left multiplication.
    edges = tuple(item.edge_kernel if isinstance(item, MixtureTransformKernel) else item
                  for item in reversed(kernel.kernels))
    if any(not isinstance(edge, ForwardEdgeKernel) for edge in edges):
        raise ValueError("Bingham closure requires a forward path.")

    records = tuple(edge.edge_record for edge in edges)
    prepared = [
        tuple((item.weight, _component_moments(item.component, integration_steps))
              for item in record.distribution.normalized_components() if item.weight > 0.)
        for record in records
    ]
    components = []
    for index, branch in enumerate(product(*prepared)):
        weight, moments = branch[0]
        for next_weight, next_moments in branch[1:]:
            moments = _compose_moments(moments, next_moments)
            weight *= next_weight
        components.append(_close_component(moments, str(index), weight, integration_steps))

    parent, child = path.target_frame, path.source_frame
    lineage = tuple(dict.fromkeys(
        edge_id for edge in edges
        for edge_id in (edge.edge_record.edge_id, *sorted(edge.latent_dependency_ids()))))
    sources = tuple(dict.fromkeys(source for record in records for source in record.provenance.source_ids))
    return TransformDistributionStamped(parent, child, path.resolved_stamp,
        parent + "__to__" + child, METHOD, TransformDistribution(tuple(components)),
        approximation=APPROXIMATION,
        provenance=TransformProvenance(method=METHOD, derived_from_edge_ids=lineage, source_ids=sources))
