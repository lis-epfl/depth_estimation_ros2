#!/usr/bin/env python3
"""Exports a side-choice classifier checkpoint (refinement 4: the learned 3-way choice at F7's d2s up-head, an MLP 55 -> 32 -> 32 -> 3
with ReLUs and an input standardisation) to the .fsc weights file read by src/side_choice.cu (side_load).

  export_side.py <checkpoint .pt> <out .fsc> --frf <refinement stage .frf> [--wratio 1.3] [--margin 0.4] [--veto-thr 0.5] [--veto-r 8] [--veto-rb 0]
                 [--soft-nearer 0.85] [--mask-thr 0.15]

The checkpoint holds 'net' (mu, sd, l0 / l1 / l2 weights and biases) and 'cfg' (k 55, width 32, n_out 3, the deployed gate '1.5,1.0',
live 0.001, the training gate wratio / wdiff). The decision settings of refinement 4 are stored with the weights: the test-time wide gate
(--wratio, at least the training one), the margin a change needs over the default choice (p(choice) - p(default) > margin), the thin
veto (a change towards NEARER is undone where the thin-structure probability of the protection detector exceeds --veto-thr within
--veto-r pixels, unless p(choice) - p(default) > --soft-nearer; a change towards FARTHER is undone where it exceeds --veto-thr within
--veto-rb pixels) and the detector threshold of the refinement stage's protection mask (--mask-thr). The classifier's learned-feature
cues use the refinement stage's encoder (the stage it was trained with, grey, C 16): --frf names that stage's weights file, whose encoder
checksum is stored, and the pipeline refuses a stage file with another encoder.
File: 32 x 32-bit header words, then float32 mu[55], sd[55], l0.weight[32,55], l0.bias[32], l1.weight[32,32], l1.bias[32],
l2.weight[3,32], l2.bias[3] (PyTorch order).
  words 0-7   int32: 0x31435346 "FSC1", version 1, K 55, width 32, outputs 3, veto radius nearer, veto radius farther, 0
  words 8-23  float32: gate ratio 1.5, gate diff 1.0, live 0.001, wide ratio, wide diff, margin bg, margin fg, margin mix, veto thr,
              soft nearer margin, mask thr, encoder checksum (sum of its 864 weights), encoder abs-sum, 0, 0, 0
  words 24-31 int32: 0
The S2M2-derived model weights are CC BY-NC 4.0 (MODEL_LICENSE.md)."""
import argparse
import struct
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('out')
    ap.add_argument('--frf', required=True, help='the refinement stage whose encoder the classifier was trained with')
    ap.add_argument('--wratio', type=float, default=1.3, help='test-time wide gate ratio (>= the training one)')
    ap.add_argument('--margin', default='0.4', help='one value or bg/fg/mix')
    ap.add_argument('--veto-thr', type=float, default=0.5)
    ap.add_argument('--veto-r', type=int, default=8)
    ap.add_argument('--veto-rb', type=int, default=0)
    ap.add_argument('--soft-nearer', type=float, default=0.85)
    ap.add_argument('--mask-thr', type=float, default=0.15)
    a = ap.parse_args()
    import torch
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg, sd = ck['cfg'], ck['net']
    if int(cfg.get('k', 0)) != 55 or int(cfg.get('width', 0)) != 32 or int(cfg.get('n_out', 3)) != 3:
        sys.exit(f'export_side: this format holds K 55 / width 32 / 3 outputs only (checkpoint cfg {cfg})')
    if cfg.get('gate') != '1.5,1.0' or abs(float(cfg.get('live', 1e-3)) - 1e-3) > 1e-9:
        sys.exit(f'export_side: trained for another head gate ({cfg.get("gate")}, live {cfg.get("live")})')
    wr0, wd0 = float(cfg.get('wratio', 1.1)), float(cfg.get('wdiff', 0.0))
    if a.wratio < wr0:
        sys.exit(f'export_side: the test-time gate {a.wratio} may only be narrower than the training gate {wr0}')
    mg = [float(x) for x in a.margin.split('/')]
    mg = mg * 3 if len(mg) == 1 else mg
    if len(mg) != 3 or not all(0.0 <= x < 1.0 for x in mg):
        sys.exit('export_side: --margin = one value or bg/fg/mix, each in [0, 1)')
    if not (0.0 < a.veto_thr < 1.0 and 0.0 < a.mask_thr < 1.0 and 0.0 <= a.soft_nearer and 0 <= a.veto_r <= 16 and 0 <= a.veto_rb <= 16):
        sys.exit('export_side: veto / mask settings out of range')
    shapes = {'mu': (55,), 'sd': (55,), 'l0.weight': (32, 55), 'l0.bias': (32,), 'l1.weight': (32, 32), 'l1.bias': (32,),
              'l2.weight': (3, 32), 'l2.bias': (3,)}
    if sorted(sd.keys()) != sorted(shapes.keys()):
        sys.exit(f'export_side: unexpected parameters {sorted(sd.keys())}')
    parts = []
    for k, shp in shapes.items():
        v = sd[k].detach().float().cpu().numpy()
        if tuple(v.shape) != shp:
            sys.exit(f'export_side: {k} has shape {tuple(v.shape)}, expected {shp}')
        if not np.isfinite(v).all():
            sys.exit(f'export_side: {k} holds non-finite values')
        if k == 'sd' and not (v > 0).all():
            sys.exit('export_side: sd must be > 0')
        parts.append(v.astype('<f4').ravel())
    w = np.concatenate(parts)
    blob = open(a.frf, 'rb').read()
    if blob[:8] != b'F7RFINE1':
        sys.exit(f'export_side: {a.frf} is not a refinement weights file')
    ints = struct.unpack('<16i', blob[8:72])
    if ints[1] != 1 or ints[2] != 16:
        sys.exit(f'export_side: the stage file needs the grey encoder with C 16 (enc {ints[1]}, C {ints[2]})')
    off = 168 + (32 if ints[0] >= 3 else 0)
    enc = np.frombuffer(blob, '<f4', 864, off).astype(np.float64)
    cks, cka = float(enc.sum()), float(np.abs(enc).sum())
    hdr = (struct.pack('<8i', 0x31435346, 1, 55, 32, 3, a.veto_r, a.veto_rb, 0)
           + struct.pack('<16f', 1.5, 1.0, 1e-3, a.wratio, wd0, mg[0], mg[1], mg[2], a.veto_thr, a.soft_nearer, a.mask_thr, cks, cka, 0, 0, 0)
           + struct.pack('<8i', *([0] * 8)))
    assert len(hdr) == 128 and w.size == 3057, (len(hdr), w.size)
    with open(a.out, 'wb') as f:
        f.write(hdr)
        f.write(w.tobytes())
    print(f'export_side: {a.out} ({128 + 4 * w.size} bytes; wide gate {a.wratio} / {wd0}, margins {mg}, veto p > {a.veto_thr} '
          f'r {a.veto_r} / {a.veto_rb}, soft nearer {a.soft_nearer}, mask thr {a.mask_thr}; encoder of {a.frf.rsplit("/", 1)[-1]}: '
          f'checksum {cks:.6g} / {cka:.6g})')


if __name__ == '__main__':
    main()
