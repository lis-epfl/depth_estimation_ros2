#!/usr/bin/env python3
"""Round 36: the fleet mapper's state machine run over the box frames IN TIME ORDER (multi_agent_pkgs mapping_util map_builder.cpp
with omninxt_planner.launch.py: voxel 0.2 m, local grid 10 x 10 x 4 m snapped to the voxel size, min_points_per_voxel 10, occupied at
counter >= 1, free at <= -1, counter in [-2, 10]; per cloud: voxels with >= 1 point stop rays, rays go to the centre of every border
voxel of the local grid, crossed voxels get -1, voxels with >= 10 points get +1), under three POLICIES:
  now       the mapper as it is
  persist   a ray ALSO stops at a voxel the map holds as occupied; such a voxel without points in this cloud gets -1 (it fades in
            <= 10 clouds if the obstacle left), and nothing behind it is cleared by that ray
  persist3  as persist, and a voxel with >= 10 points gets +3 instead of +1 (an obstacle seen once survives three missed clouds)
Reported: voxels INSIDE the box (centre in the box solid, front layer) that the map holds free at the end / ever; voxels of the box's
SHADOW (centre hidden behind the box solid from the drone in every frame) held free at the end; clouds that cleared shadow voxels.
The 57 frames are the dataset's (19 consecutive climb frames, then 38 hover frames, 28 of them picked because `refine` leaked).
  obstacle_map_sequence.py <label>=<cloud dir> [...]"""
import csv, glob, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

D = os.environ['MAP_DATASET'].rstrip('/') + '/'     # an obstacle dataset in the box set's format
VS, RANGE, MINPTS, OCC, FREE, VMIN, VMAX = 0.2, np.array([10.0, 10.0, 4.0]), 10, 1, -1, -2, 10
box = json.load(open(D + 'box.json')); x0 = box['front_face_x_m']; x1 = x0 + box['size_x_m']; yc = box['centre_y_m']; hy = box['size_y_m'] / 2
BMIN = np.array([x0, yc - hy, 0.0]); BMAX = np.array([x1, yc + hy, box['top_z_m']])
poses = {r['stamp_s']: r for r in csv.DictReader(open(D + 'poses.csv'))}
stamps = sorted(poses, key=float)
P = {s: np.array([float(poses[s][k]) for k in ('imu_x', 'imu_y', 'imu_z')]) for s in stamps}
G0 = np.floor((np.min([P[s] for s in stamps], 0) - RANGE / 2) / VS) * VS - VS; GDIM = (np.ceil((np.max([P[s] for s in stamps], 0) + RANGE / 2 - G0) / VS) + 2).astype(int)
cen = G0 + (np.stack(np.meshgrid(*[np.arange(n) for n in GDIM], indexing='ij'), -1) + 0.5) * VS


def hits_box(o, pts):
    d = pts - o; L = np.linalg.norm(d, axis=-1); u = d / np.maximum(L[..., None], 1e-9)
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (BMIN - o) / u; t2 = (BMAX - o) / u
    tn = np.nanmax(np.minimum(t1, t2), -1); tf = np.nanmin(np.maximum(t1, t2), -1)
    return (tf > np.maximum(tn, 0)) & (tf < L)                      # the box lies between o and the point


inbox = np.all((cen > BMIN) & (cen < BMAX), -1); front = inbox & (cen[..., 0] < x0 + VS)
shadow = np.ones(GDIM, bool)
for s in stamps:
    lo = np.floor((P[s] - RANGE / 2) / VS) * VS
    shadow &= hits_box(P[s], cen) & ~inbox & np.all((cen > lo) & (cen < lo + np.floor(RANGE / VS + 1e-9) * VS), -1)


def run(d, policy):
    m = np.zeros(GDIM, np.int32); ever_free = np.zeros(GDIM, bool); leak_frames = 0; inc = 3 if policy == 'persist3' else 1
    for s in stamps:
        f = glob.glob(os.path.join(d, s + '_cloud.bin')) + glob.glob(os.path.join(d, s + '_box_sector.npy'))
        B = np.load(f[0]) if f[0].endswith('.npy') else np.fromfile(f[0], dtype=np.float32).reshape(-1, 3)
        r = poses[s]; q = Rot.from_quat([float(r[k]) for k in ('imu_qx', 'imu_qy', 'imu_qz', 'imu_qw')]); p = P[s]
        W = q.apply(B.astype(float)) + p
        lo = np.floor((p - RANGE / 2) / VS) * VS; ldim = np.floor(RANGE / VS + 1e-9).astype(int); l0 = np.rint((lo - G0) / VS).astype(int)
        idx = np.floor((W - lo) / VS).astype(int); ok = np.all((idx >= 0) & (idx < ldim), 1); idx = idx[ok] + l0
        cnt = np.zeros(GDIM, np.int32); np.add.at(cnt, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)
        stop = cnt > 0
        if policy != 'now':
            stop = stop | (m >= OCC)
        g = np.stack(np.meshgrid(*[np.arange(n) for n in ldim], indexing='ij'), -1).reshape(-1, 3)
        bd = g[np.any((g == 0) | (g == ldim - 1), 1)]
        ends = lo + (bd + 0.5) * VS; dv = ends - p; L = np.linalg.norm(dv, axis=1); u = dv / L[:, None]
        ts = np.arange(0.0, L.max() + VS, VS / 4)
        pts = p + ts[None, :, None] * u[:, None, :]; vi = np.floor((pts - G0) / VS).astype(int)
        valid = (ts[None] <= L[:, None]) & np.all((vi >= l0) & (vi < l0 + ldim), -1)
        vi = np.clip(vi, 0, GDIM - 1); st = stop[vi[..., 0], vi[..., 1], vi[..., 2]] & valid
        first = np.where(st.any(1), st.argmax(1), ts.size)
        before = valid & (np.arange(ts.size)[None] < first[:, None])
        cleared = np.zeros(GDIM, bool); c = vi[before]; cleared[c[:, 0], c[:, 1], c[:, 2]] = True; cleared &= ~stop
        fade = np.zeros(GDIM, bool)
        if policy != 'now':
            hitv = vi[np.arange(len(first))[first < ts.size], first[first < ts.size]]
            fade[hitv[:, 0], hitv[:, 1], hitv[:, 2]] = True; fade &= (cnt == 0)
        if (cleared & shadow).any():
            leak_frames += 1
        m = np.where(cleared | fade, np.maximum(VMIN, m - 1), m); m = np.where(cnt >= MINPTS, np.minimum(VMAX, m + inc), m)
        ever_free |= (m <= FREE)
    return dict(front_free_end=int((front & (m <= FREE)).sum()), front_free_ever=int((front & ever_free).sum()), front_occ_end=int((front & (m >= OCC)).sum()), nfront=int(front.sum()),
                shadow_free_end=int((shadow & (m <= FREE)).sum()), nshadow=int(shadow.sum()), leak_frames=leak_frames)


if __name__ == '__main__':
    print(f'box voxels (front layer, centre inside the box) {int(front.sum())}; shadow voxels (hidden in every frame) {int(shadow.sum())}; {len(stamps)} clouds')
    for arg in sys.argv[1:]:
        lab, d = arg.split('=')
        for pol in ('now', 'persist', 'persist3'):
            r = run(d, pol)
            print(f"{lab:22s} {pol:9s} | box voxels free at the end {r['front_free_end']:2d}, ever {r['front_free_ever']:2d}, occupied at the end {r['front_occ_end']:2d} of {r['nfront']} | "
                  f"shadow voxels free at the end {r['shadow_free_end']:3d} of {r['nshadow']} | clouds that cleared shadow voxels {r['leak_frames']:2d}/{len(stamps)}", flush=True)
