#!/usr/bin/env python3
"""Exports a protection-mask detector checkpoint (round 30, thin_det30.Det with C = 8: 3x3 (12 -> 8), 3x3 dilation 2, 3x3 dilation 4,
3x3, 1x1 (8 -> 1), ReLUs; or the dilation order 4, 2, 1, 1 (cfg 'dil')) to the .fpd weights file of src/fine_refine.cu (frf_set_protect).

  export_protect.py <checkpoint .pt> <out .fpd> [--thr 0.10]

The checkpoint holds 'net' (the state dict: body.0 / body.2 / body.4 / body.6 / body.8 weights and biases) and 'cfg' (C, nin).
File: 16 x 32-bit header words (0x31445046 "FPD1", version 1, C 8, inputs 12, dilations 1 2 4 1, thr, deg 0.3, prot 0.65, window
5 x 9, wide window 15, 0, 0), then the float32 weights in PyTorch order. The S2M2-derived model weights are CC BY-NC 4.0
(MODEL_LICENSE.md)."""
import argparse
import struct
import sys

import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('ckpt')
    ap.add_argument('out')
    ap.add_argument('--thr', type=float, default=0.10, help='default threshold of sigmoid(logit) (the pipeline may override it)')
    a = ap.parse_args()
    import torch
    ck = torch.load(a.ckpt, map_location='cpu', weights_only=False)
    cfg, sd = ck['cfg'], ck['net']
    dil = [int(v) for v in cfg.get('dil', [1, 2, 4, 1])]
    if dil not in ([1, 2, 4, 1], [4, 2, 1, 1]):
        sys.exit(f'export_protect: dilations {dil}: only 1 2 4 1 or 4 2 1 1')
    if int(cfg.get('C', 0)) != 8 or int(cfg.get('nin', 0)) != 12:
        sys.exit(f'export_protect: this format holds C 8 / 12 inputs only (checkpoint cfg {cfg})')
    if not 0.0 < a.thr < 1.0:
        sys.exit('export_protect: --thr must be in (0, 1)')
    shapes = {'body.0.weight': (8, 12, 3, 3), 'body.0.bias': (8,), 'body.2.weight': (8, 8, 3, 3), 'body.2.bias': (8,),
              'body.4.weight': (8, 8, 3, 3), 'body.4.bias': (8,), 'body.6.weight': (8, 8, 3, 3), 'body.6.bias': (8,),
              'body.8.weight': (1, 8, 1, 1), 'body.8.bias': (1,)}
    if sorted(sd.keys()) != sorted(shapes.keys()):
        sys.exit(f'export_protect: unexpected parameters {sorted(sd.keys())}')
    parts = []
    for k, shp in shapes.items():
        v = sd[k].detach().float().cpu().numpy()
        if tuple(v.shape) != shp:
            sys.exit(f'export_protect: {k} has shape {tuple(v.shape)}, expected {shp}')
        if not np.isfinite(v).all():
            sys.exit(f'export_protect: {k} holds non-finite values')
        parts.append(v.astype('<f4').ravel())
    w = np.concatenate(parts)
    hdr = struct.pack('<8i', 0x31445046, 1, 8, 12, *dil) + struct.pack('<3f', a.thr, 0.3, 0.65) + struct.pack('<5i', 5, 9, 15, 0, 0)
    assert len(hdr) == 64 and w.size == 2633
    with open(a.out, 'wb') as f:
        f.write(hdr)
        f.write(w.tobytes())
    print(f'export_protect: {a.out} ({64 + 4 * w.size} bytes, thr {a.thr}, dilations {dil})')


if __name__ == '__main__':
    main()
