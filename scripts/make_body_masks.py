#!/usr/bin/env python3
"""Make the static body masks of one drone: the parts of the drone itself (propeller guard, clips) that each fisheye camera sees.

The cameras look out just above the propeller guard, so its translucent band crosses the lower part of every image. On the fleet's
airframe it lies below the view that is measured and a mask is optional; where a part of the drone is in view it can give close false
points. The node blanks the masked pixels in the network input and never reports a value there. When a mask is needed: docs/calibration_and_masks.md.

Input: a few hundred four-camera sets recorded WHILE FLYING (the scene must move behind the guard), either
    --bag  FLIGHT_BAG            a rosbag2 with the driver's CAM_A..CAM_D/compressed topics (needs rosbag2_py, i.e. a sourced ROS 2), or
    --images DIR                 DIR/cam0 .. DIR/cam3 with the same number of image files each
and the drone's calibration (--calib kalibr_imucam_chain.yaml). Output in config/calibration/body_masks/<name of this computer> of the
package (--drone: another name, --out: another folder). The launch file looks there first, and git does not track it: an update keeps it.
When the fit of a camera is weak the folder gets the ending _check, and the launch file does not use it.
    cam0.png .. cam3.png         camera resolution, 8 bit, 255 = keep, 0 = body
    overlay.jpg                  the masks drawn on one frame per camera: CHECK IT BY EYE
    fit.json                     the fitted curves and residuals

Method, per camera: over the frames, the temporal standard deviation of the grey image and the temporal mean of its gradient vector
(large only where an edge does not move). (1) image circle: circle fit to the strongest static ring near the calibrated lens limit;
(2) guard band: per column the first and last strong static edge in the lower part of the circle, robust cubic fits of both edges;
(3) opaque parts on the band: connected regions of low temporal std or strong static edges that touch the band; (4) unless --band-only,
also everything below the band (in the rectified pairs that strip is a thin crescent the network fills with the band's near values);
(5) closing and dilation by 4 px.

    python3 scripts/make_body_masks.py --bag ~/bags/flight1 --calib config/calibration/kalibr_imucam_chain.yaml"""
import argparse
import glob
import json
import math
import os
import socket

import cv2
import numpy as np
import yaml

T_E, T_E2, T_SD, PAD, DIL = 25.0, 40.0, 10.0, 2, 4
TOPICS = ['/oak_ffc_4p_driver_node/CAM_%s/compressed' % c for c in 'ABCD']


def kb(th, k):
    return th * (1 + k[0] * th**2 + k[1] * th**4 + k[2] * th**6 + k[3] * th**8)


def lens_limit(cam, theta_max, fallback_deg):
    """largest usable angle from the axis (the node's rule): image radius theta_max - 4 px, or where the polynomial stops increasing"""
    fx, fy, cx, cy = cam['intrinsics']; k = cam['distortion_coeffs']; th = prev = 0.0
    if theta_max > 0:
        target = theta_max - 4.0 / (0.5 * (fx + fy))
        while th < 2.3:
            th += 5e-4; v = kb(th, k)
            if v <= prev:
                return th - 5e-4
            if v >= target:
                return th
            prev = v
        return 2.3
    fb = math.radians(fallback_deg)
    while th < fb:
        th += 5e-4; v = kb(th, k)
        if v <= prev:
            return th - 5e-4
        prev = v
    return fb


def load_chain(path):
    s = open(path).read()
    if s.startswith('%YAML'):
        s = s.split('\n', 1)[1]
    c = yaml.safe_load(s)
    return [c['cam%d' % k] for k in range(4)]


def frames_from_bag(bag, n_max):
    """-> list of sets, each the JPEG bytes of the four cameras (sets with one common stamp, spread over the bag)"""
    import rosbag2_py
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import CompressedImage

    def reader():
        r = rosbag2_py.SequentialReader()
        sid = 'mcap' if glob.glob(os.path.join(bag, '*.mcap')) or bag.endswith('.mcap') else 'sqlite3'
        r.open(rosbag2_py.StorageOptions(uri=bag, storage_id=sid), rosbag2_py.ConverterOptions('', ''))
        r.set_filter(rosbag2_py.StorageFilter(topics=TOPICS))
        return r
    r = reader(); count = 0
    while r.has_next():
        if r.read_next()[0] == TOPICS[0]:
            count += 1
    if count == 0:
        raise SystemExit(f'no {TOPICS[0]} messages in {bag}')
    step = max(1, count // n_max); r = reader(); sets = {}; seen = {t: 0 for t in TOPICS}; out = []
    while r.has_next() and len(out) < n_max:
        topic, data, _ = r.read_next(); j = seen[topic]; seen[topic] += 1
        if j % step:
            continue
        m = deserialize_message(data, CompressedImage); key = (m.header.stamp.sec, m.header.stamp.nanosec)
        sets.setdefault(key, {})[TOPICS.index(topic)] = bytes(m.data)
        if len(sets[key]) == 4:
            s = sets.pop(key); out.append([s[k] for k in range(4)])
    print(f'{bag}: {count} sets, using {len(out)} (every {step}.)')
    return out


def frames_from_dir(d, n_max):
    lists = [sorted(glob.glob(os.path.join(d, 'cam%d' % k, '*'))) for k in range(4)]
    n = min(len(x) for x in lists)
    if n == 0:
        raise SystemExit(f'{d}/cam0..cam3 must hold image files')
    idx = np.unique(np.linspace(0, n - 1, min(n, n_max)).astype(int))
    print(f'{d}: {n} sets, using {len(idx)}')
    return [[lists[k][i] for k in range(4)] for i in idx]


def read(item, grey):
    flag = cv2.IMREAD_GRAYSCALE if grey else cv2.IMREAD_COLOR
    if isinstance(item, (bytes, bytearray)):
        return cv2.imdecode(np.frombuffer(item, np.uint8), flag)
    return cv2.imread(item, flag)


def stats(sets, k):
    """temporal std of the grey image and |temporal mean of its gradient vector| for camera k"""
    g0 = read(sets[0][k], True); H, W = g0.shape
    stack = np.zeros((len(sets), H, W), np.uint8); sx = np.zeros((H, W), np.float64); sy = np.zeros_like(sx)
    for n, s in enumerate(sets):
        g = read(s[k], True)
        if g is None or g.shape != (H, W):
            raise SystemExit(f'camera {k}: unreadable image or size change in set {n}')
        stack[n] = g
        f = cv2.GaussianBlur(g.astype(np.float32), (0, 0), 1.0)
        sx += cv2.Sobel(f, cv2.CV_32F, 1, 0, ksize=3); sy += cv2.Sobel(f, cv2.CV_32F, 0, 1, ksize=3)
    return stack.std(0).astype(np.float32), (np.hypot(sx, sy) / len(sets)).astype(np.float32)


def fit_ring(E, cx, cy, R0):
    ys, xs = np.nonzero(E > T_E2); r = np.hypot(xs - cx, ys - cy); m = np.abs(r - R0) < 70
    xs, ys = xs[m], ys[m]; w = E[ys, xs].astype(np.float64); xs, ys = xs.astype(np.float64), ys.astype(np.float64)
    xc, yc, R = cx, cy, R0
    for _ in range(6):
        if len(xs) < 20:
            break
        A = np.stack([xs, ys, np.ones_like(xs)], 1); b = xs**2 + ys**2
        sol, *_ = np.linalg.lstsq(A * w[:, None], b * w, rcond=None)
        xc, yc = sol[0] / 2, sol[1] / 2; R = math.sqrt(max(sol[2] + xc**2 + yc**2, 1.0))
        res = np.abs(np.hypot(xs - xc, ys - yc) - R); keep = res < max(5.0, 2.5 * np.median(res))
        xs, ys, w = xs[keep], ys[keep], w[keep]
    return xc, yc, R


def robust_poly(x, y, deg=3, it=5):
    keep = np.ones(len(x), bool); p = None
    for _ in range(it):
        if keep.sum() < deg + 3:
            break
        p = np.polyfit(x[keep], y[keep], deg); res = y - np.polyval(p, x)
        mad = np.median(np.abs(res[keep] - np.median(res[keep]))) + 1e-6
        keep = np.abs(res) < max(2.5, 2.5 * 1.4826 * mad)
    if p is None:
        raise SystemExit('the guard band was not found (too few static edges): were the frames recorded in flight, with the scene moving?')
    return p, keep, y - np.polyval(p, x)


def build(E, sd, cam, thlim, below):
    HH, WW = E.shape; fx, fy, cx, cy = cam['intrinsics']; R_lim = 0.5 * (fx + fy) * kb(thlim, cam['distortion_coeffs'])
    xc, yc, Rr = fit_ring(E, cx, cy, R_lim)
    yy, xx = np.mgrid[0:HH, 0:WW]; inside = np.hypot(xx - xc, yy - yc) < Rr - 8
    strong = (E > T_E) & inside
    y0 = int(yc + 0.35 * Rr); xs, top, bot = [], [], []
    for x in range(int(xc - Rr) + 10, int(xc + Rr) - 10):
        if x < 0 or x >= WW or y0 >= HH:
            continue
        rows = np.nonzero(strong[y0:, x])[0] + y0
        if len(rows) < 2:
            continue
        t = rows[0]; b = rows[rows <= t + 140][-1]
        if b - t >= 12:
            xs.append(x); top.append(t); bot.append(b)
    xs, top, bot = np.array(xs, float), np.array(top, float), np.array(bot, float)
    pt, kt, rt = robust_poly(xs, top); pb, kb_, rb = robust_poly(xs, bot)
    X = np.arange(WW); yt = np.polyval(pt, X) - PAD; yb = np.polyval(pb, X) + PAD
    band = (yy >= yt[None, :]) & (yy <= yb[None, :])
    near_band = cv2.dilate(band.astype(np.uint8), np.ones((13, 13), np.uint8)) > 0
    lowsd = ((sd < T_SD) & inside).astype(np.uint8); edges = ((E > T_E2) & inside & ~band).astype(np.uint8)
    cand = cv2.morphologyEx(np.maximum(lowsd, edges), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(cand)
    parts = np.zeros((HH, WW), bool); kept = []
    for c in range(1, n):
        comp = lab == c; area = st[c, cv2.CC_STAT_AREA]
        if area >= 60 and (comp & near_band).any():
            filled = comp.astype(np.uint8).copy(); cnts, _ = cv2.findContours(filled, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(filled, cnts, -1, 1, -1); parts |= filled > 0; kept.append(int(area))
    if below:
        band = band | (yy >= yt[None, :])
    body = (band | parts) & (np.hypot(xx - xc, yy - yc) < Rr + 12)
    body = cv2.morphologyEx(body.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9)))
    body = cv2.dilate(body, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * DIL + 1, 2 * DIL + 1))) > 0
    lens = np.hypot(xx - cx, yy - cy) <= R_lim
    info = dict(ring=[float(xc), float(yc), float(Rr)], R_lim=float(R_lim), band_cols=int(len(xs)), top_inliers=float(kt.mean()),
                bot_inliers=float(kb_.mean()), top_resid_px=float(np.median(np.abs(rt[kt]))), bot_resid_px=float(np.median(np.abs(rb[kb_]))),
                band_height_px_centre=float(np.polyval(pb, xc) - np.polyval(pt, xc)), parts_px=kept,
                body_share_of_lens_disk=float((body & lens).sum() / lens.sum()), poly_top=pt.tolist(), poly_bot=pb.tolist())
    return body, info, (cx, cy, R_lim)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--bag', default=''); ap.add_argument('--images', default='')
    ap.add_argument('--calib', required=True)
    ap.add_argument('--theta-max', default='0,0,0,0', help="lens image-circle radius in focal lengths per camera (the node's lens_theta_max)")
    ap.add_argument('--fov-limit-deg', type=float, default=103.0)
    ap.add_argument('--drone', default=socket.gethostname(), help='name of the drone (its computer or its frame), default: this computer')
    ap.add_argument('--out', default='', help='folder for the masks, default: config/calibration/body_masks/<drone> of this package')
    ap.add_argument('--sets', type=int, default=300)
    ap.add_argument('--band-only', action='store_true', help='mask the band and the parts on it only, not the strip below')
    a = ap.parse_args()
    if bool(a.bag) == bool(a.images):
        raise SystemExit('give --bag or --images')
    home = os.path.join(os.path.dirname(os.path.dirname(os.path.realpath(__file__))), 'config', 'calibration')
    if not a.out and not os.path.isdir(home):
        raise SystemExit(f'{home} does not exist: run the script from the source folder of the package or give --out')
    cams = load_chain(a.calib); tm = [float(x) for x in a.theta_max.split(',')]
    sets = frames_from_bag(a.bag, a.sets) if a.bag else frames_from_dir(a.images, a.sets)
    if len(sets) < 50:
        print(f'WARNING: only {len(sets)} sets: the statistics need a few hundred frames of a flight')
    infos = {}; tiles = []; masks = []; weak = []
    for k in range(4):
        sd, E = stats(sets, k)
        body, info, (cx, cy, R_lim) = build(E, sd, cams[k], lens_limit(cams[k], tm[k], a.fov_limit_deg), not a.band_only)
        masks.append(np.where(body, 0, 255).astype(np.uint8)); infos['cam%d' % k] = info
        print(f'cam{k}: band found in {info["band_cols"]} columns, median |residual| {info["top_resid_px"]:.1f} / {info["bot_resid_px"]:.1f} px, '
              f'{info["band_height_px_centre"]:.0f} px high at the centre; body = {100 * info["body_share_of_lens_disk"]:.1f} % of the lens disk')
        if info['band_cols'] < 200 or max(info['top_resid_px'], info['bot_resid_px']) > 10:
            weak.append(k); print(f'  WARNING cam{k}: weak fit, look at overlay.jpg')
        img = read(sets[len(sets) // 2][k], False).copy(); red = img.copy(); red[body] = (0, 0, 255)
        img = cv2.addWeighted(img, 0.6, red, 0.4, 0)
        cnts, _ = cv2.findContours(body.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE); cv2.drawContours(img, cnts, -1, (0, 255, 255), 1)
        cv2.circle(img, (int(round(cx)), int(round(cy))), int(round(R_lim)), (255, 255, 0), 1)
        tiles.append(cv2.resize(img, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))
    a.out = a.out or os.path.join(home, 'body_masks', a.drone + ('_check' if weak else ''))
    os.makedirs(a.out, exist_ok=True)                       # all four masks or none: a failure above leaves the old ones as they are
    for k in range(4):
        cv2.imwrite(os.path.join(a.out, 'cam%d.png' % k), masks[k])
    cv2.imwrite(os.path.join(a.out, 'overlay.jpg'), np.vstack([np.hstack(tiles[:2]), np.hstack(tiles[2:])]))
    json.dump(infos, open(os.path.join(a.out, 'fit.json'), 'w'), indent=1)
    print(f'wrote {a.out}/cam0..3.png, overlay.jpg (red = masked, cyan = lens limit), fit.json')
    if weak and a.out.endswith('_check'):
        print(f'NOT USED by the launch file (an earlier mask of this drone stays in use): weak fit of camera {weak}. Record a flight with more '
              f'movement, or look at overlay.jpg and, if the masks are right, rename the folder to {a.drone}')
    else:
        print('LOOK AT overlay.jpg before the next flight: the launch file uses config/calibration/body_masks/<drone> from the next start on')


if __name__ == '__main__':
    main()
