"""Representative poses for an already resolved transform tree."""

from probtf.distributions import RepresentativePolicy
from probtf.geometry import DeterministicTransform


def representative_poses(records, root, policy=RepresentativePolicy.HIGHEST_WEIGHT_COMPONENT_MODE):
    """Project a parent-first snapshot into root-relative poses for display or fixtures."""
    poses = {root: DeterministicTransform.identity()}
    for record in records:
        local = record.distribution.representative(policy).transform
        poses[record.child_frame_id] = local.then(poses[record.parent_frame_id])
    return poses
