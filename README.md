# ProbTF integrated packages

This repository combines native probabilistic transforms, ROS 1 transport, symmetry-aware grasping, deflection compensation, and the staged Grape flight-parameter estimator.
Python source is owned by the catkin package that installs it; there is no shared top-level `src/` relay.

## Package layout

- `ros/core/probtf_msgs`: message-only package for the native v2 wire contract
- `ros/core/probtf_core`: owns `probtf`, `probtf_ros`, the reusable C++
  latest-snapshot evaluator, and the C++ ProbTF/TF bridge
- `ros/estimators/probtf_estimators`: installs evidence fusion and estimation
  helpers used by the examples
- `ros/core/probtf_rviz`: RViz-native displays for a single probabilistic pose
  and a complete probabilistic transform tree
- [`ros/utils/relative_pose_visualizer`](ros/utils/relative_pose_visualizer/README.md)
  displays one relative ProbTF's orientation and Cartesian translation marginals
- `ros/examples/relative_coords_from_paired_imu`: raw `/imu` to continuous Gaussian/Bingham ProbTF
  ([usage and ported equations](ros/examples/relative_coords_from_paired_imu/README.md)), plus legacy symbolic URDF
  materialization
- `ros/examples/probtf_orientation_demo`: gyro, gravity, and magnetic
  orientation estimation
- `ros/examples/symaware_grasp`: grasp beliefs, v2 ProbTF publication, lookup,
  visualization, and symmetry-aware IK
- `ros/examples/probtf_switch_press_demo`: continuous image-feedback approach with
  a flexible arm, a translucent rigid reference, finite body predictions, and an actual-reach lamp
- `ros/examples/deflecomp`: ROS-free compensation/simulation libraries and ROS
  runtime packages
- `ros/examples/grape-param-estim`: rosbag inspection, six-component diagonal-Q EM, fixed-Q augmented EnKF / EnRTS parameter estimation, and posterior-predictive PID evaluation

Each Python namespace lives below its owning package's `src/` directory.
The root `setup.py` only aggregates these first-party package roots for non-catkin development.

## Installation

For ROS use, place the repository in a catkin workspace and build the packages directly.
A separate root `pip install` is not required.
When upgrading an existing catkin_tools workspace from an earlier layout, run
`catkin clean probtf_core` before rebuilding to remove stale Python bridge and
estimator artifacts from the devel space.

Bingham orientation samples use one ROS-independent C++ BACG implementation;
Python exposes a compiled wrapper and RViz links the same library. See
[sampling and the paper reference](ros/core/probtf_core/docs/sampling.md).

```bash
cd /path/to/catkin_ws
catkin build probtf_msgs probtf_core probtf_rviz probtf_estimators relative_coords_from_paired_imu probtf_orientation_demo \
  symaware_grasp probtf_switch_press_demo deflecomp_core deflecomp_sim deflecomp_ros grape_param_estim
source devel/setup.bash
```

For Python-only development, install the first-party aggregate:

```bash
python3 -m pip install -e .
```

The Bingham normalizer used by `probtf` is vendored under `probtf._vendor`.
Root installation does not package or require the external BinghamNLL submodule.
Optional dependencies are available with `python3 -m pip install -e '.[visualization,examples,test]'`.

## Native v2 messages

The transform law is a weighted mixture of `ProbabilisticTransformComponent`.
Each component contains a `BinghamOrientation` and a `ConditionalGaussianTranslation`, including the 3-by-9 rotation/translation coupling matrix.
Metadata uses `Provenance` and `ApproximationInfo`.

Runtime transport uses:

- `ProbabilisticTransformStamped` on `/probtf` for dynamic physical edges
- `ProbabilisticTransformArray` on `/probtf_batch` for an atomic complete
  latest-only dynamic snapshot
- `ProbabilisticTransformArray` on `/probtf_static` for the complete static set
- `TransformEvidenceStamped` for likelihood/natural-parameter evidence
- `OrientationDistributionStamped` for orientation-only posteriors

The legacy two-IMU boundary uses the example-owned
`relative_coords_from_paired_imu/ImuKinematics` message, outside `probtf_msgs`.

Quaternion arrays use `[w, x, y, z]`; ROS quaternion fields are converted at the adapter boundary.
The removed v1 partial transform messages are not part of the runtime or generated message set.

## Listener and lookup

`ProbTfBroadcaster` publishes native records.
`ProbTfListener` provides an in-process timestamped graph, while `RosProbTfListener` subscribes to `/probtf` and `/probtf_static` with a bounded history per edge.
Both listeners provide:

- `lookup_path(target_frame, source_frame, ...)`
- `lookup_kernel(target_frame, source_frame, ...)`
- `lookup_point_moments(target_frame, source_frame, point, ...)`
- `can_lookup(...)` and `wait_for_lookup(...)`

Temporal selection is explicit through `TemporalPolicy` (`EXACT`, `LATEST`, `NEAREST_WITHIN_TOLERANCE`, or `LATEST_COMMON`).
Forward/inverse traversal uses the same latent physical edge rather than constructing an independent inverse distribution.

The C++ `probtf_bridge_node` handles TF import and export.
It connects native topics to `/tf` and `/tf_static`, keeps one pending sample per physical edge, and publishes a complete `/probtf_batch` snapshot without queuing intermediate states.
The legacy per-edge `/probtf` stream remains available through `publish_individual_dynamic:=true` (the generic default); deflecomp disables it because its C++ consumer reads the batch directly.

The C++ point-moment evaluator supports Dirac, uniform, and finite Bingham orientations, conditional Gaussian translation, mixtures, and forward path composition.
It retains the Python evaluator's explicit rejection of stochastic inverse moments and unresolved repeated latent dependencies.
ROS callbacks and computation use a fixed callback thread plus one worker; if a new batch arrives during evaluation, the superseded result is discarded.

## Demo launches

```bash
# Native ProbTF <-> TF bridge
roslaunch probtf_core probtf_bridge.launch

# RViz-native ProbTF tree display (after a producer is running)
rviz -d "$(rospack find probtf_rviz)/rviz/probtf_tree.rviz"

# Two-IMU full transform and orientation-only estimation
roslaunch relative_coords_from_paired_imu imu_relative_pose.launch parent_frame_id:=imu_parent child_frame_id:=imu_child
roslaunch probtf_orientation_demo orientation_filter.launch

# Symmetry-aware grasp workflow and joint-controlled chain point cloud
roslaunch symaware_grasp probabilistic_tf_demo.launch
roslaunch symaware_grasp prob_tf_link_cloud.launch

# Integrated demo: continuous probabilistic IK, flexible/rigid arms, and switch approach
roslaunch probtf_switch_press_demo switch_press_demo.launch

# Deflection-compensation simulation and multi-frame viewer/runtime
roslaunch deflecomp_sim sim_with_deflecomp.launch
roslaunch deflecomp_ros deflecomp_frames.launch viewer:=true

# Grape staged diagonal-Q -> fixed-Q parameter-estimation GUI
rosrun grape_param_estim run_gui.py
```

See `docs/lectures/probtf_jmaa_kernel_architecture.md` for the distribution, graph, kernel, temporal, and approximation contracts.
See [the integrated switch demo](ros/examples/probtf_switch_press_demo/README.md) for build/run steps, information boundaries, collision checking, and records.
See `ros/examples/grape-param-estim/README.md` for the packaged rosbag demos, staged workflow, dimension breakdown, and forecast-performance notes.
