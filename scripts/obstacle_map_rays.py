#!/usr/bin/env python3
"""Round 36: the fleet mapper's per-frame ray rule replayed on depth clouds of the box dataset (multi_agent_pkgs mapping_util
map_builder.cpp with the settings of omninxt_planner.launch.py: grid 10 x 10 x 4 m around the drone, voxel 0.2 m, origin snapped to
the voxel size; a voxel with >= 1 point STOPS rays; a voxel with >= 10 points counts as occupied (+1); rays go from the sensor to the
centre of every border voxel and clear (-1) every voxel they cross before the first stop).
Per frame: border rays whose line crosses the box solid (box.json); a ray LEAKS when no stop voxel lies on it up to its exit from the
box (it then clears box voxels and the shadow behind). Also: box voxels facing the drone with 0 points / with < 10 points.
  obstacle_map_rays.py <label>=<dir with <stamp>_cloud.bin or <stamp>_box_sector.npy> [...]     -> table + out/mapreplay_<label>.json
Clouds are cropped to 25 deg of azimuth around the box (as the dataset's depth_outputs), body (IMU) frame -> room with poses.csv."""
import csv, glob, json, os, sys
import numpy as np
from scipy.spatial.transform import Rotation as Rot

D = os.environ['MAP_DATASET'].rstrip('/') + '/'     # an obstacle dataset in the box set's format
OUT = os.environ.get('MAP_OUT', '.').rstrip('/') + '/'
VS, RANGE = float(os.environ.get('MAP_VS', 0.2)), np.array([10.0, 10.0, 4.0])
box = json.load(open(D + 'box.json')); x0 = box['front_face_x_m']; x1 = x0 + box['size_x_m']; yc = box['centre_y_m']; hy = box['size_y_m'] / 2
BMIN = np.array([x0, yc - hy, 0.0]); BMAX = np.array([x1, yc + hy, box['top_z_m']])
poses = {r['stamp_s']: r for r in csv.DictReader(open(D + 'poses.csv'))}
LEAK = {r['stamp_s']: r for r in csv.DictReader(open(D + 'map_replay_leaks.csv'))} if os.path.exists(D + 'map_replay_leaks.csv') else {}


def frame(cloud_b, r):
    p = np.array([float(r[k]) for k in ('imu_x', 'imu_y', 'imu_z')]); q = Rot.from_quat([float(r[k]) for k in ('imu_qx', 'imu_qy', 'imu_qz', 'imu_qw')])
    W = q.apply(cloud_b.astype(float)) + p
    az = np.arctan2(W[:, 1] - p[1], W[:, 0] - p[0]); mid = np.arctan2(yc - p[1], (x0 + x1) / 2 - p[0])
    W = W[np.abs((az - mid + np.pi) % (2 * np.pi) - np.pi) < np.radians(25)]
    origin = np.floor((p - RANGE / 2) / VS) * VS; dim = np.floor(RANGE / VS + 1e-9).astype(int)
    idx = np.floor((W - origin) / VS).astype(int); ok = np.all((idx >= 0) & (idx < dim), 1); idx = idx[ok]
    cnt = np.zeros(dim, np.int32); np.add.at(cnt, (idx[:, 0], idx[:, 1], idx[:, 2]), 1)
    # border voxel centres (room frame)
    g = np.stack(np.meshgrid(np.arange(dim[0]), np.arange(dim[1]), np.arange(dim[2]), indexing='ij'), -1).reshape(-1, 3)
    bd = g[(g[:, 0] == 0) | (g[:, 0] == dim[0] - 1) | (g[:, 1] == 0) | (g[:, 1] == dim[1] - 1) | (g[:, 2] == 0) | (g[:, 2] == dim[2] - 1)]
    ends = origin + (bd + 0.5) * VS; d = ends - p; L = np.linalg.norm(d, axis=1); u = d / L[:, None]
    # slab test against the box solid
    bmin, bmax = BMIN, BMAX
    if os.environ.get('MAP_VOXBOX'):                       # variant: the box grown to the voxels it touches
        bmin = origin + np.floor((BMIN - origin) / VS) * VS; bmax = origin + (np.floor((BMAX - origin - 1e-6) / VS) + 1) * VS
    with np.errstate(divide='ignore', invalid='ignore'):
        t1 = (bmin - p) / u; t2 = (bmax - p) / u
    tn = np.nanmax(np.minimum(t1, t2), 1); tf = np.nanmin(np.maximum(t1, t2), 1)
    hit = (tf > np.maximum(tn, 0)) & (tn < L)
    rays = np.where(hit)[0]; leak = 0; leak_top = 0; nray = len(rays); ntop = 0; cast = 0
    MEAS = float(os.environ.get('MAP_MEASURED_DEG', 0))     # variant: a ray is cast only toward a direction that holds a point
    if MEAS:
        dw = W - p; dw /= np.linalg.norm(dw, axis=1)[:, None]
    for i in rays:
        if MEAS and not np.any(dw @ u[i] > np.cos(np.radians(MEAS))):
            continue
        cast += 1
        ts = np.arange(0.0, min(tf[i], L[i]) + 1e-9, VS / 10)
        v = np.floor((p + ts[:, None] * u[i] - origin) / VS).astype(int); inside = np.all((v >= 0) & (v < dim), 1)
        stopped = bool(np.any(cnt[v[inside, 0], v[inside, 1], v[inside, 2]] > 0))
        zin = p[2] + tn[i] * u[i, 2]; top = zin >= 1.6
        ntop += top; leak += (not stopped); leak_top += (not stopped) and top
    # box voxels on the face toward the drone (first voxel layer in x that the box touches)
    vb0 = np.floor((BMIN - origin) / VS).astype(int); vb1 = np.floor((BMAX - origin - 1e-6) / VS).astype(int)
    face = cnt[vb0[0], vb0[1]:vb1[1] + 1, vb0[2]:vb1[2] + 1]; col = cnt[vb0[0]:vb1[0] + 1, vb0[1]:vb1[1] + 1, vb0[2]:vb1[2] + 1].sum((0, 1))
    return dict(rays=nray, cast=int(cast), leak=int(leak), rays_top=int(ntop), leak_top=int(leak_top), face0=int((face == 0).sum()), face_lt10=int((face < 10).sum()), nface=int(face.size),
                layers0=int((col == 0).sum()), layers_lt10=int((col < 10).sum()), nlay=int(col.size))


def main():
    for arg in sys.argv[1:]:
        lab, d = arg.split('='); res = {}
        for f in sorted(glob.glob(os.path.join(d, '*_cloud.bin')) + glob.glob(os.path.join(d, '*_box_sector.npy'))):
            s = os.path.basename(f)[:15]
            if s not in poses:
                continue
            B = np.load(f) if f.endswith('.npy') else np.fromfile(f, dtype=np.float32).reshape(-1, 3)
            res[s] = dict(frame(B, poses[s]), phase=poses[s]['phase'])
        json.dump(res, open(OUT + f'mapreplay_{lab}.json', 'w'))
        line = []
        for ph in dict.fromkeys(v['phase'] for v in res.values()):       # the recording's own phases, in their order
            rr = [v for v in res.values() if v['phase'] == ph]
            line.append(f"{ph[:10]}: frames with a leaking ray {sum(v['leak'] > 0 for v in rr)}/{len(rr)}, leak rays {sum(v['leak'] for v in rr)}/{sum(v['rays'] for v in rr)} [cast {sum(v['cast'] for v in rr)}] "
                        f"(top {sum(v['leak_top'] for v in rr)}/{sum(v['rays_top'] for v in rr)}), box layers 0 pts {sum(v['layers0'] for v in rr)}/{sum(v['nlay'] for v in rr)}, <10 pts {sum(v['layers_lt10'] for v in rr)}")
        print(f'{lab:16s} | ' + ' | '.join(line), flush=True)
        mode = lab.split('@')[0]
        if mode in ('f7', 'refine', 'refine4') and lab.endswith('@team'):
            a = np.array([[int(LEAK[s]['leak_' + mode]), int(v['leak'] > 0)] for s, v in res.items()])
            print(f"     agreement with the dataset's map_replay_leaks.csv: {int((a[:, 0] == a[:, 1]).sum())}/{len(a)}; team leak & mine not {int(((a[:, 0] == 1) & (a[:, 1] == 0)).sum())}, mine & team not {int(((a[:, 0] == 0) & (a[:, 1] == 1)).sum())}")


if __name__ == '__main__':
    main()
