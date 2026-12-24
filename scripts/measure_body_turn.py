#!/usr/bin/env python3
"""How is the drone's own frame (the motion-capture body) turned against the frame of the calibration, in which the depth node gives its points?

    python3 scripts/measure_body_turn.py nxt6 [nxt1 ...] [--cloud /depth/pointcloud/combined] [--seconds 120]

nxt6, nxt1: the frames of OTHER drones on /tf. They fly around this one, 0.7 to 4 m away, to all sides, above and below it, for a minute or two. The depth node of this drone runs, or a recording of /tf and
of the cloud is played back (ros2 bag play), also on another computer. This drone may stand on a table. Take body_from_calib out of its settings before.

The points of the other drone stand where the cameras see it, the motion capture says where it is. The turn that makes both agree is printed as the line body_from_calib for the settings of this drone
(docs/calibration_and_masks.md, "The frame of the points"). It changes with the motion-capture body and, by a few tenths of a degree, with the calibration file: measure again after a change of either.
Needs numpy and ROS only.
"""
import argparse
import sys
import time

import numpy as np

NEAR, FAR = 0.7, 4.0          # [m] distance of the other drone
BODY = 0.25                   # [m] half its width
GAP = 0.1                     # [s] longest gap between two poses


def cross(v):
    return np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])


def turn(v):
    """rotation matrix of the rotation vector v [rad]"""
    a = np.linalg.norm(v)
    k = cross(v / a) if a > 1e-12 else np.zeros((3, 3))
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def degrees_of(m):
    return float(np.degrees(np.arccos(np.clip((np.trace(m) - 1) / 2, -1, 1))))


def matrix(q):
    """of the quaternion x, y, z, w"""
    x, y, z, w = q / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
                     [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
                     [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)]])


def seen(points, c, reach):
    """In which direction do the points of a thing stand that is expected at c?   None: too few, or something else (a wall, the floor) stands beside it at the same distance"""
    r = np.linalg.norm(c)
    n = np.linalg.norm(points, axis=1)
    angle = np.arccos(np.clip(points @ (c / r) / n, -1, 1))
    body = np.arcsin(min(1.0, BODY / r))
    here = (n > r - 0.4) & (n < r + 0.3)
    on = here & (angle < body + reach)
    beside = here & (angle > body + reach) & (angle < body + reach + np.radians(5))
    if on.sum() < 15 or beside.sum() > 0.15 * on.sum():
        return None
    d = points[on] / n[on, None]
    m = d.mean(0)
    for _ in range(5):                                       # the middle of most of them: single points far off do not count
        w = 1 / (1 + (np.linalg.norm(d - m, axis=1) / (0.6 * body)) ** 2)
        m = (d * w[:, None]).sum(0) / w.sum()
    return m / np.linalg.norm(m)


def fit(views):
    """views: (place of the other drone in the drone's frame, points of the cloud near it).   R, t with: point in the drone's frame = R x point of the cloud + t; number of views used; their scatter [deg]"""
    R, t = np.eye(3), np.zeros(3)
    for reach in np.radians([9, 9, 9, 6, 6, 6, 4, 4, 4, 4]):
        A, y = [], []
        for place, points in views:
            c = R.T @ (place - t)
            m = seen(points, c, reach)
            if m is None:
                continue
            u = c / np.linalg.norm(c)
            P = np.eye(3) - np.outer(u, u)                   # across the line of sight only: how far away the points stand does not matter
            A.append(np.hstack([-P @ cross(u), -P / np.linalg.norm(c)]))
            y.append(P @ m)
        if len(A) < 12:
            return None
        A, y = np.stack(A), np.stack(y)
        x = np.zeros(6)
        hold = np.diag([0, 0, 0, 0.02, 0.02, 1.0]) * len(A)  # (the shift upward cannot be told from the other drone's markers sitting below its middle)
        for _ in range(15):
            off = np.linalg.norm(A @ x - y, axis=1)
            w = 1 / (1 + (off / (2 * max(np.median(off), np.radians(0.3)))) ** 2) ** 2
            x = np.linalg.solve(np.einsum('n,nki,nkj->ij', w, A, A) + hold, np.einsum('n,nki,nk->i', w, A, y))
        t = t + R @ x[3:]
        R = R @ turn(-x[:3])
    return R, t, len(A), float(np.degrees(np.median(off)))


def report(views):
    f = fit(views)
    if f is None:
        print(f'{len(views)} views of the other drones, too few of them can be used: fly closer (0.7 to 4 m), at least 1 m away from walls and the floor')
        return 1
    R, t, used, scatter = f
    half = [fit(views[:len(views) // 2]), fit(views[len(views) // 2:])]
    unsure = degrees_of(half[0][0].T @ half[1][0]) if all(half) else 99.0
    heading, pitch, roll = np.degrees([np.arctan2(R[1, 0], R[0, 0]), -np.arcsin(R[2, 0]), np.arctan2(R[2, 1], R[2, 2])])
    a = degrees_of(R)
    print(f'{len(views)} views of the other drones, {used} used, their directions scatter by {scatter:.1f} degrees')
    print(f'The drone\'s frame is turned against the calibration\'s frame by {a:.1f} degrees (heading {heading:+.1f}, pitch {pitch:+.1f}, roll {roll:+.1f}) and shifted by {100 * t[0]:+.0f}, {100 * t[1]:+.0f} cm.'
          f' At 4 m that is {4 * np.sin(np.radians(a)):.2f} m')
    print(f'The first and the second half of the measurement differ by {unsure:.1f} degrees' if unsure < 99 else 'The measurement is too short to be checked by its halves')
    if used < 100 or unsure > 0.7:
        print('NOT SURE ENOUGH: measure for longer, with the other drone on all sides, above and below')
        return 1
    if a < 0.5:
        print('The two frames agree: nothing to correct')
        return 0
    T = np.eye(4)
    T[:3, :3], T[:2, 3] = R, t[:2]
    print('For config/calibration/drone_params.yaml of this drone:\n    body_from_calib: [' + ',   '.join(', '.join(f'{v:.5f}' for v in row) for row in T) + ']')
    print('Then start the depth node again and measure once more WITHOUT taking the line out: less than 0.5 degrees must be left')
    return 0


def listen(others, topic, seconds):
    import rclpy
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import PointCloud2
    from tf2_msgs.msg import TFMessage
    rclpy.init()
    node = rclpy.create_node('measure_body_turn')
    poses, parent, clouds, views, own, last = {}, {}, [], [], [''], [0.0]

    def on_tf(msg):
        for x in msg.transforms:
            p, q, s = x.transform.translation, x.transform.rotation, x.header.stamp
            parent[x.child_frame_id] = x.header.frame_id
            track = poses.setdefault(x.child_frame_id, [])
            track.append((s.sec + 1e-9 * s.nanosec, np.array([p.x, p.y, p.z]), np.array([q.x, q.y, q.z, q.w])))
            if len(track) > 4000:
                del track[:2000]

    def on_cloud(msg):
        own[0] = msg.header.frame_id
        last[0] = time.monotonic()
        clouds.append(msg)
        del clouds[:-20]

    def at(name, s):
        """place and turn of a frame at the time s, or None"""
        track = poses.get(name, [])
        i = next((k for k in range(len(track) - 1, -1, -1) if track[k][0] <= s), None)
        if i is None or i + 1 >= len(track) or track[i + 1][0] - track[i][0] > GAP:
            return None
        (a, p, q), (b, p2, q2) = track[i], track[i + 1]
        k = (s - a) / (b - a)
        return p + k * (p2 - p), matrix((1 - k) * q + k * (q2 if q @ q2 >= 0 else -q2))

    def use(msg):
        """the views of one cloud; False: its poses have not come yet"""
        s = msg.header.stamp.sec + 1e-9 * msg.header.stamp.nanosec
        if not poses.get(own[0]) or poses[own[0]][-1][0] <= s:
            return False
        me = at(own[0], s)
        if me is None:
            return True
        xyz = None
        for name in others:
            it = at(name, s)
            if it is None or parent.get(name) != parent.get(own[0]):
                continue
            place = me[1].T @ (it[0] - me[0])
            if not NEAR < np.linalg.norm(place) < FAR:
                continue
            if xyz is None:
                at_byte = {f.name: f.offset for f in msg.fields}
                raw = np.frombuffer(msg.data, np.uint8).reshape(-1, msg.point_step)
                xyz = np.concatenate([raw[:, at_byte[k]:at_byte[k] + 4] for k in 'xyz'], 1).copy().view(np.float32)
            near = xyz[np.linalg.norm(xyz - place, axis=1) < 1.2]
            views.append((place, near[::max(1, len(near) // 1500)].astype(float)))
        return True

    node.create_subscription(TFMessage, '/tf', on_tf, QoSProfile(depth=500))
    node.create_subscription(PointCloud2, topic, on_cloud, QoSProfile(depth=2, reliability=ReliabilityPolicy.BEST_EFFORT))      # (never holds the depth node up)
    begin = said = time.monotonic()
    print(f'Listening to {topic} and /tf for {seconds:.0f} s (or until Ctrl-C)', flush=True)
    try:
        while time.monotonic() - begin < seconds:
            rclpy.spin_once(node, timeout_sec=0.05)
            while clouds and use(clouds[0]):
                clouds.pop(0)
            if time.monotonic() - said > 5:
                said = time.monotonic()
                gone = [n for n in [own[0]] + others if n and n not in poses]
                print('  no cloud comes' if not own[0] or said - last[0] > 3 else f'  no pose of {", ".join(gone)} on /tf; there are: {", ".join(sorted(poses)) or "none"}' if gone
                      else f'  {len(views)} views of {", ".join(others)} in the clouds of {own[0]}', flush=True)
    except KeyboardInterrupt:
        pass
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return views


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('others', nargs='+', help='frames of the other drones on /tf')
    p.add_argument('--cloud', default='/depth/pointcloud/combined')
    p.add_argument('--seconds', type=float, default=120)
    a = p.parse_args()
    return report(listen(a.others, a.cloud, a.seconds))


if __name__ == '__main__':
    sys.exit(main())
