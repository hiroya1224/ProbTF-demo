#!/usr/bin/env python3
"""Inspect a single relative ProbTF in its parent frame."""

from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass

import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.ticker import MaxNLocator
from mpl_toolkits.mplot3d import Axes3D
import numpy as np
import rospy

from probtf.distributions import OrientationKind
from probtf.geometry import quat_to_rotmat
from probtf.probability.sampling import sample_bingham_orientation
from probtf_msgs.msg import ProbabilisticTransformStamped
from probtf_ros.v2_conversions import transform_distribution_from_msg


AXES = 'XYZ'
PLANES = ((0, 1), (1, 2), (2, 0))
COLORS = ('#b44447', '#248059', '#315cba')
GRID_SIZE = 81
POSITION_SAMPLES = 128


@dataclass(frozen=True)
class GaussianGroup:
    weight: float
    means_mm: np.ndarray
    covariance_mm2: np.ndarray


def project_density(groups, axes, points):
    """Evaluate a linear marginal, keeping singular Gaussian support explicit."""
    density = np.zeros(len(points))
    supports = []
    for group in groups:
        means = group.means_mm[:, axes]
        covariance = group.covariance_mm2[np.ix_(axes, axes)]
        values, vectors = np.linalg.eigh(covariance)
        if values[0] <= np.finfo(float).eps * max(values[-1], 0.) * len(axes):
            offset = 3. * np.sqrt(max(0., values[-1])) * vectors[:, -1]
            supports.append((means, offset))
            continue
        whitening = vectors / np.sqrt(values)
        grid = points @ whitening
        centers = means @ whitening
        scale = group.weight / (len(means) * np.sqrt(np.prod(2. * np.pi * values)))
        for start in range(0, len(centers), 32):
            delta = grid[:, None, :] - centers[None, start:start+32, :]
            distance = np.einsum('ijk,ijk->ij', delta, delta)
            density += scale * np.exp(-.5 * distance).sum(axis=1)
    return density, supports


def position_grids(groups):
    lower, upper = [], []
    for group in groups:
        margin = 4. * np.sqrt(np.maximum(0., np.diag(group.covariance_mm2)))
        lower.append(group.means_mm.min(axis=0) - margin)
        upper.append(group.means_mm.max(axis=0) + margin)
    lower, upper = np.min(lower, axis=0), np.max(upper, axis=0)
    midpoint = (lower + upper) / 2.
    half_width = (upper-lower).max() / 2.
    if half_width == 0.:
        half_width = 1.
    return np.linspace(midpoint-half_width, midpoint+half_width, GRID_SIZE).T


def prepare_snapshot(message, sample_count):
    record = transform_distribution_from_msg(message)
    components = record.distribution.normalized_components()
    if not components:
        raise ValueError('The transform distribution has no positive-weight components.')
    rng = np.random.default_rng(29)
    counts = rng.multinomial(sample_count, [item.weight for item in components])
    rotations, groups = [], []
    for item, count in zip(components, counts):
        component = item.component
        orientation = component.orientation
        coupled = np.any(component.translation.rotation_coupling) and orientation.kind is not OrientationKind.DIRAC
        marginal_count = max(1, round(POSITION_SAMPLES * item.weight)) if coupled else 0
        quaternions = sample_bingham_orientation(orientation, max(count, marginal_count), rng)
        rotations.extend(quat_to_rotmat(q) for q in quaternions[:count])
        if coupled:
            means = [component.conditional_translation_mean(q) for q in quaternions[:marginal_count]]
        else:
            means = [component.translation.mean_at_reference]
        groups.append(GaussianGroup(item.weight, 1000. * np.asarray(means),
                                    1e6 * component.translation.residual_covariance))
    grids = position_grids(groups)
    planes = []
    for horizontal, vertical in PLANES:
        x, y = np.meshgrid(grids[horizontal], grids[vertical])
        density, supports = project_density(groups, (horizontal, vertical), np.column_stack((x.ravel(), y.ravel())))
        planes.append((density.reshape(x.shape), supports))
    profiles = [project_density(groups, (i,), grids[i, :, None]) for i in range(3)]
    dominant = max(components, key=lambda item: item.weight).component.orientation
    return record, message.header.stamp.to_nsec(), np.stack(rotations), dominant, grids, planes, profiles


class DistributionPlot:
    def __init__(self, topic):
        self.topic = topic
        self.figure = plt.figure(figsize=(15.5, 7.2), facecolor='white')
        self.figure.canvas.manager.set_window_title('Relative Pose Distribution')
        self.figure.subplots_adjust(left=.04, right=.98, top=.84, bottom=.10, wspace=.44, hspace=.54)
        layout = self.figure.add_gridspec(2, 4, width_ratios=(1.6, 1., 1., 1.))
        self.orientation = self.figure.add_subplot(layout[:, 0], projection=Axes3D.name, proj_type='ortho')
        self.orientation.set_axes_locator(self.square_viewport)
        self.planes = [self.figure.add_subplot(layout[0, j]) for j in range(1, 4)]
        self.profiles = [self.figure.add_subplot(layout[1, j]) for j in range(1, 4)]
        self.title = self.figure.text(.035, .95, 'Relative Pose Distribution', size=17, weight='semibold')
        self.status = self.figure.text(.035, .905, 'Waiting for '+topic, size=10, color='#49546b')
        self.figure.text(.04, .834, 'Relative orientation', size=12)
        self.orientation_detail = self.figure.text(.04, .044, '', size=9, color='#49546b')
        self.first_stamp = None

    @staticmethod
    def square_viewport(axes, _renderer):
        # Equal limits need a square screen viewport on older mplot3d, too.
        slot = axes.get_position(original=True)
        figure = axes.figure
        return slot.shrunk_to_aspect(1., slot, fig_aspect=figure.get_figheight()/figure.get_figwidth()).anchored('C', slot)

    def draw(self, snapshot):
        record, stamp, rotations, dominant, grids, planes, profiles = snapshot
        if self.first_stamp is None or stamp < self.first_stamp:
            self.first_stamp = stamp
        self.title.set_text(record.parent_frame_id + ' → ' + record.child_frame_id)
        self.status.set_text(f'{self.topic}    |    Stamp {stamp//10**9}.{stamp%10**9:09d}'
                             f'    |    +{(stamp-self.first_stamp)*1e-9:.2f} s    |    {record.authority}')
        self.draw_orientation(rotations, dominant)
        for plot, (i, j), (density, supports) in zip(self.planes, PLANES, planes):
            self.draw_plane(plot, grids[i], grids[j], AXES[i]+AXES[j], density, supports)
        peak_density = max(density.max() for density, _ in profiles)
        for i, (plot, (density, supports)) in enumerate(zip(self.profiles, profiles)):
            plot.clear()
            plot.set(title=f'{AXES[i]} marginal', xlabel=f'{AXES[i]} [mm]', ylabel='Density [1/mm]')
            plot.set_xlim(grids[i, 0], grids[i, -1])
            if peak_density > 0.:
                plot.set_ylim(0., 1.06*peak_density)
            plot.xaxis.set_major_locator(MaxNLocator(4))
            plot.yaxis.set_major_locator(MaxNLocator(4))
            plot.grid(alpha=.17)
            if np.any(density > 0):
                plot.plot(grids[i], density, color=COLORS[i], lw=1.8)
                plot.fill_between(grids[i], density, color=COLORS[i], alpha=.13)
            if supports:
                plot.plot(np.concatenate([means[:, 0] for means, _ in supports]),
                          np.zeros(sum(len(means) for means, _ in supports)), '|', color=COLORS[i],
                          transform=plot.get_xaxis_transform(), label='Point support')
                plot.legend(fontsize=8, loc='upper right')
        self.figure.canvas.draw_idle()

    def draw_orientation(self, rotations, dominant):
        ax = self.orientation
        elevation, azimuth = ax.elev, ax.azim
        ax.clear()
        ax.view_init(elev=elevation, azim=azimuth)
        phi, theta = np.meshgrid(np.linspace(0., 2.*np.pi, 25), np.linspace(0., np.pi, 25))
        ax.plot_wireframe(np.cos(phi)*np.sin(theta), np.sin(phi)*np.sin(theta), np.cos(theta),
                          rstride=3, cstride=3, color='#a7b5c5', alpha=.28, linewidth=.45)
        mode = quat_to_rotmat(dominant.mode_wxyz)
        for i, color in enumerate(COLORS):
            ax.scatter(*rotations[:, :, i].T, color=color, s=8, alpha=.30, depthshade=False,
                       label=f'Child +{AXES[i]}')
            ax.quiver(0., 0., 0., *mode[:, i], color=color, linewidth=1.8, arrow_length_ratio=.12)
        for axis in (ax.xaxis, ax.yaxis, ax.zaxis):
            axis.set_major_locator(MaxNLocator(3))
        ax.set(xlim=(-1.05, 1.05), ylim=(-1.05, 1.05), zlim=(-1.05, 1.05),
               xlabel='Parent X', ylabel='Parent Y', zlabel='Parent Z')
        if hasattr(ax, 'set_box_aspect'):
            ax.set_box_aspect((1., 1., 1.))
        ax.legend(loc='lower center', bbox_to_anchor=(.5, 1.02), ncol=3, fontsize=8, frameon=False)
        quat = ', '.join(f'{q:+.4f}' for q in dominant.mode_wxyz)
        detail = f'Component mode q (wxyz)  [{quat}]'
        if dominant.kind is OrientationKind.FINITE_BINGHAM:
            gaps = np.linalg.eigvalsh(dominant.backend_parameter_matrix())[:-1]
            detail += '\nBingham eigenvalue gaps  ' + ', '.join(f'{-gap:.3g}' for gap in gaps)
        else:
            detail += '\nOrientation  ' + dominant.kind.value
        self.orientation_detail.set_text(detail)

    @staticmethod
    def draw_plane(plot, x, y, axes, density, supports):
        plot.clear()
        plot.set(title=f'{axes} marginal', xlabel=f'{axes[0]} [mm]', ylabel=f'{axes[1]} [mm]')
        plot.set_xlim(x[0], x[-1])
        plot.set_ylim(y[0], y[-1])
        plot.set_aspect('equal', adjustable='box')
        plot.xaxis.set_major_locator(MaxNLocator(4))
        plot.yaxis.set_major_locator(MaxNLocator(4))
        if np.any(density > 0):
            dx, dy = (x[1]-x[0])/2., (y[1]-y[0])/2.
            plot.imshow(density, origin='lower', cmap='Blues', interpolation='bilinear',
                        extent=(x[0]-dx, x[-1]+dx, y[0]-dy, y[-1]+dy))
        for means, offset in supports:
            if np.any(offset):
                plot.add_collection(LineCollection(np.stack((means-offset, means+offset), axis=1),
                                                   colors='#315cba', alpha=.3, linewidths=.7))
            else:
                plot.scatter(*means.T, color='#315cba', marker='+', s=19, alpha=.55)


def main():
    rospy.init_node('relative_pose_visualizer')
    topic = rospy.get_param('~topic', '/probtf')
    parent = rospy.get_param('~parent_frame', '').lstrip('/')
    child = rospy.get_param('~child_frame', '').lstrip('/')
    sample_count = int(rospy.get_param('~orientation_samples', 800))
    if sample_count < 1:
        raise ValueError('orientation_samples must be positive.')
    pending = deque(maxlen=1)
    plot = DistributionPlot(topic)
    worker = ThreadPoolExecutor(max_workers=1)
    future = None

    def receive(message):
        if parent and message.header.frame_id.lstrip('/') != parent:
            return
        if child and message.child_frame_id.lstrip('/') != child:
            return
        pending.append(message)

    def update():
        nonlocal future
        if rospy.is_shutdown():
            plt.close(plot.figure)
            return
        if future is not None and future.done():
            try:
                plot.draw(future.result())
            except (ImportError, ValueError, RuntimeError, np.linalg.LinAlgError) as error:
                plot.status.set_text(f'{topic}    |    {error}')
                plot.figure.canvas.draw_idle()
                rospy.logwarn_throttle(2., str(error))
            future = None
        if future is None and pending:
            future = worker.submit(prepare_snapshot, pending.pop(), sample_count)

    subscriber = rospy.Subscriber(topic, ProbabilisticTransformStamped, receive, queue_size=1)
    timer = plot.figure.canvas.new_timer(interval=400)
    timer.add_callback(update)
    timer.start()
    try:
        plt.show()
    finally:
        timer.stop()
        subscriber.unregister()
        worker.shutdown(wait=False)


if __name__ == '__main__':
    main()
