#!/usr/bin/env python3
"""Export a trained fine refinement stage (round 23 FineRefine2 checkpoint, round 24 FineRefine4 checkpoint with agg 'soft' or without
extras and with or without head2 (FineRefine5 checkpoints with its extras unused load as well; FineRefine6 checkpoints with the ctx2 forms
below), or an older R23L_a 'fine' checkpoint) into the weights file the node loads (parameter refine_model; src/fine_refine.cu), plus a
JSON copy of its configuration for humans.

    python3 scripts/export_refine.py net_020000.pt models/f7_refine.frf [--guard 0.3,3,3]

The .frf file: 8 bytes 'F7RFINE1', 16 int32 (version, enc 0 rgb / 1 grey, C, K, J, head 0 mlp / 1 ctx / 2 dw / 3 ctx2, dwk, mid, gky,
gkx, number of weights, smr, dky, dkx, aggk, form), 24 float32 (span, amp, eps, geg, sms, smt, deg, beta, offsets delta_k [16]), (version
3 only, round 25: 8 float32 = prot, the no-decrease protection fraction in (0, 1) set by --prot, and 7 zeros; version 4, round 26: 8
float32 = prot in (0, 1], the lattice steps laty, latx, the correction lattice steps cy, cx (0, 0 unless --corr-lattice asks for a
coarser one), 1 for a block head (then laty, latx = the block by, bx), 2 for an S2D block head (then the block sy, sx) or 3 for a
row-lattice S2D head (then ry, sx) and 2 zeros), then the
float32 weights in PyTorch layout:
enc.0 weight [C,Cin,3,3], bias [C]; enc.2 weight [C,C], bias [C]; h0 weight [mid,K+8,kh,kh] (aggregated cues: [mid,K+10,kh,kh]),
bias [mid]; (dw: hd weight [mid,dwk,dwk], bias [mid]); (ctx2: h0b weight [midb,mid,3,3], bias [midb]; head3: then h0c weight
[midb,midb,3,3], bias [midb]); h1 weight [midb,midb], bias [midb]; h2 weight [2,midb], bias [2] (midb = mid except for the ctx2 forms);
mid = the head width, 32 (every head), or 16 (mlp / ctx / ctx2 heads, round 24), 24 (ctx2 forms). Head 3 'ctx2' = FineRefine4 head2 = 1
with head 'ctx' (round 24): a second 3x3 conv h0b (mid -> mid, ReLU) after the first 3x3 layer. Version 1 (every head; int 15 = 0) unless
the checkpoint is one of the FineRefine6 ctx2 forms (design_r24/learn/fine_refine6.py: midb, hdil, head3): version 2 with the form word
int 15 = midb | hdil << 8 | head3 << 12 (h0b mid -> midb, dilation hdil; head3 1 = a third 3x3 layer h0c midb -> midb, ReLU, after h0b;
the checkpoint's h0b.0 / h0b.2), so that older package builds (version 1 only) refuse the file. Supported ctx2 forms (mid, midb, hdil,
head3): two layers 16/16, 32/32 (version 1), 16/32, 24/16, 32/16, 24/24; 16/16 and 16/32 with hdil 2; 16/16 with head3 1. Refused by
name, because no kernel implements them and a file written without them would silently run another function: cfg hd3 (FineRefine10:
second layer dilated by 3), cfg hdyx (second layer dilated by (dy, dx)) on every head but the one 2 x 1 block head listed below (so
on every dense head, FineRefine10, and with every pair other than [1, 2]), and the S2D block heads (cfg sy / sx, FineRefine12) and
row-lattice S2D heads (cfg ry / sx, FineRefine13) other than those listed below. --guard overrides the edge guard
(geg,gky,gkx; R23L_a checkpoints have none and get 0.3,3,3 as the round-23 deployment). --smooth r,sigma,tau,deg[,dky,dkx] sets /
overrides the correction smoothing
(FineRefine2 smr / sms / smt / deg / dky / dkx; round 23 phase 3 deployment 2,1.5,0.1,0.3,5,9; r 0 = off; zeros in the header = off, so
files written before the smoothing existed still load and behave as before). Aggregated cues (round 24 FineRefine4 agg 'soft',
design_r24/learn/fine_refine4.py): 2 extra head inputs after the 8 cues (soft-argmax offset / span and max probability of the K cosines
box-averaged over aggk x aggk on reference-valid pixels, softmax temperature beta); aggk = 0 / beta = 0 in the header = none (every older
file). FineRefine4's agg 'full' and cellcue, and FineRefine5's aggk2 / bil are not supported by the kernels (refused).
LATTICE nets (round 26, design_r26/learn/fine_refine10.py FineRefine10: checkpoint cfg laty / latx > 1, every 3x3 head conv dilated by
(laty, latx); same state dict as FineRefine6): VERSION 4 = the version-3 layout whose 8 extension floats are (prot, laty, latx, 0 x 5).
The kernels then run the head UNDILATED on the compact grid H / laty x W / latx (= the dilated head at the lattice pixels) and the
lattice smoothing brings the correction to every pixel. A lattice file needs: laty, latx in (1, 2, 4), head ctx (with or without head2 =
ctx2 forms), no aggregated cues, the correction smoothing on (--smooth r,... with r 1..4) and the edge guard off (--guard 0,3,3; geg >=
1 is accepted as off too: it cannot hold for non-negative disparities and the lattice kernels do not evaluate it). Written only for such
checkpoints: every other checkpoint gives the same bytes as before (versions 1..3). Builds before round 26 refuse version 4.
TWO-LEVEL lattice (--corr-lattice cy,cx; design_r26/learn/plugin_lat.py with ly = cy, lx = cx on the checkpoint's net): the net as it
is (its lattice (laty, latx) from the checkpoint; (1, 1) = a net WITHOUT a lattice, e.g. the shipped default) with the raw correction
used only at the pixels y % cy == 0, x % cx == 0, cy in (laty, 2 laty), cx in (latx, 2 latx), both <= 4: the kernels run the features
and the first 3x3 head layer(s) on the net grid as before and the LAST 3x3 layer, h1, h2 only on the correction lattice (the last layer
strided by (cy / laty, cx / latx)); the lattice smoothing works with (cy, cx). VERSION 4 with the extension (prot, laty, latx, cy, cx,
0 x 3). Needs head 'ctx' with head2 (a ctx2 form), no aggregated cues, the smoothing on (r 1..4) and the edge guard off, as a lattice
net. --corr-lattice equal to the net lattice (or absent) = the files as before, byte for byte.
BLOCK heads (round 26, design_r26/learn/fine_refine10.py FineRefine11: checkpoint cfg by / bx, no laty / latx): cosines and cues only at
the pixels y % by == 0, x % bx == 0, the head on the compact grid H / by x W / bx predicts (delta, gate) for every pixel of its by x bx
block. VERSION 4 with the extension (prot, by, bx, 0, 0, 1, 0, 0); the weights as above except h0 weight [mid, K + 8 + nb - 1, 3, 3]
(nb = by bx; the nb - 1 block cues after the 8 cues) and h2 weight [2 nb, midb], bias [2 nb] (block pixel k = iy bx + ix: delta at
2 k, gate at 2 k + 1). Supported: nb = 2 or 4 (blocks 2x1, 1x2, 2x2, 4x1, 1x4), head 'ctx' (with or without head2), no aggregated
cues, K + nb - 1 <= 16, the correction smoothing on with r 1..3 (the dense kernels; the block head has no direct update) and the edge
guard off (--guard 0,3,3).
BLOCK head 2 x 1 with the SECOND 3x3 layer dilated by (dy, dx) = (1, 2) on the compact grid (FineRefine11 cfg hdyx [1, 2]; the cfg's
hdil stays 1; taps 2 px apart both ways, because a compact pixel is 2 px x 1 px): the extension is (prot, 2, 1, 0, 0, 1, 1, 2), i.e.
floats 6, 7 = (dy, dx) (0, 0 in every other file = "the form word's hdil both ways"); everything else, the weights included, as the
block file of the same form. Supported: cfg by 2 / bx 1, hdyx [1, 2], head 'ctx' with head2 1, mid 16 or 32 / midb 32, hdil 1, no
head3. Package builds before this one want floats 6, 7 = 0 and refuse such a file.
S2D BLOCK heads (round 26, design_r26/learn/fine_refine10.py FineRefine12: checkpoint cfg sy / sx, no laty / latx, no by / bx): cosines
and cues of EVERY pixel as in a net without a lattice; the head runs on the compact grid H / sy x W / sx, its first layer on the
nb = sy sx z records of each block (a 3 sy x 3 sx footprint with stride (sy, sx) on the dense grid, zero padding on the compact grid), its
last layer gives (delta, gate) for every pixel of the block. VERSION 4 with the extension (prot, sy, sx, 0, 0, 2, 0, 0); the weights as
above except h0 weight [mid, nb (K + 8), 3, 3] (input channel (iy sx + ix) (K + 8) + c, c = K cosines then 8 cues) and h2 weight
[2 nb, midb], bias [2 nb] (block pixel k = iy sx + ix: delta at 2 k, gate at 2 k + 1). Supported: (sy, sx) = (2, 2) and (2, 1) with head
'ctx', head2 1 and the form mid 16 / midb 32 (hdil 1, no head3), no aggregated cues, the correction smoothing on with r 1..3 (the dense
kernels) and the edge guard off (--guard 0,3,3). Every other (sy, sx) / head form of FineRefine12 is refused by name. Package builds
before the S2D kernels (extension float 5 = 0 or 1 only) refuse these files.
ROW-LATTICE S2D heads (round 26, design_r26/learn/fine_refine10.py FineRefine13: checkpoint cfg ry (and sx), no laty / latx, no by /
bx, no sy): cosines and cues only at the pixels of the lattice ROWS y % ry == 0 (every column) = the features of a ry x 1 block head
incl. its ry - 1 block cues (clamped disparity difference of the pixel(s) below); the head runs on the compact grid H / ry x W / sx,
its first layer on the sx z records side by side of each cell (a 3 x 3 sx footprint with stride (1, sx) on the row-compact z grid, zero
padding on the compact grid), its last layer gives (delta, gate) for every pixel of the ry x sx block. VERSION 4 with the extension
(prot, ry, sx, 0, 0, 3, 0, 0); the weights as above except h0 weight [mid, sx (K + 8 + ry - 1), 3, 3] (input channel ix (K + 8 + ry -
1) + c, c = K cosines, 8 cues, then the ry - 1 block cues) and h2 weight [2 ry sx, midb], bias [2 ry sx] (block pixel k = iy sx + ix:
delta at 2 k, gate at 2 k + 1). Supported: (ry, sx) = (2, 2) with head 'ctx', head2 1 and the forms mid 16 / midb 32 and mid 32 / midb
32 (hdil 1, no head3), no aggregated cues, K + ry - 1 <= 16, the correction smoothing on with r 1..3 (the dense kernels) and the edge
guard off (--guard 0,3,3). Every other (ry, sx) / head form of FineRefine13 is refused by name. Package builds before these kernels
(extension float 5 = 0, 1 or 2 only) refuse these files.
Needs PyTorch (only to read the checkpoint). The exported weights are derived from the S2M2-distilled F7 pipeline: CC BY-NC 4.0
(MODEL_LICENSE.md), like everything in models/."""
import argparse
import hashlib
import json
import math
import os
import struct
import sys

MAGIC = b'F7RFINE1'
NX = 8
C2FORMS = ((16, 16, 1, 0), (32, 32, 1, 0), (16, 32, 1, 0), (24, 16, 1, 0), (32, 16, 1, 0), (24, 24, 1, 0), (16, 16, 2, 0), (16, 16, 1, 1),
           (16, 32, 2, 0))


def form_text(mid, midb, hdil, head3, nin, nout=2, dyx=None):
    """the ctx2 head's layers in words (JSON 'form'; nout: 2, or 2 nb for a block head; dyx: the second layer's dilation pair, if any)"""
    dl = f' dilation ({dyx[0]}, {dyx[1]})' if dyx else (' dilation 2' if hdil == 2 else '')
    s = f'3x3 ({nin} -> {mid}), ReLU, 3x3{dl} ({mid} -> {midb}), ReLU, '
    if head3:
        s += f'3x3 ({midb} -> {midb}), ReLU, '
    return s + f'1x1 ({midb} -> {midb}), ReLU, 1x1 ({midb} -> {nout})'


def head_macs(mid, midb, head3, nin, nout=2):
    """multiply-accumulates per pixel of the ctx2 head's layers (as design_r24/learn/fine_refine6.head_macs; a block head: per
    compact-grid pixel = per block)"""
    return nin * mid * 9 + mid * midb * 9 + (midb * midb * 9 if head3 else 0) + midb * midb + midb * nout


def load_cfg_state(path):
    import torch
    ck = torch.load(path, map_location='cpu', weights_only=False)
    cfg, sd = dict(ck['cfg']), ck['net']
    if 'kind' in cfg:                                                           # R23L_a (learn/train_fine.py) format
        if cfg['kind'] != 'fine' or cfg.get('enc2', 0):
            raise SystemExit(f'export_refine: unsupported R23L_a variant {cfg}')
        cfg = dict(enc='rgb', C=cfg['C'], K=cfg['K'], span=cfg['span'], head='ctx' if cfg['ctx'] else 'mlp', mid=cfg['mid'], amp=cfg['amp'],
                   geg=0.3, gky=3, gkx=3)
    meta = {k: ck.get(k) for k in ('variant', 'step', 'tag')}
    return cfg, {k: v.detach().float().cpu().numpy() for k, v in sd.items()}, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('checkpoint')
    ap.add_argument('out', help='output .frf file (a .json with the configuration is written next to it)')
    ap.add_argument('--guard', default='', help='geg,gky,gkx (overrides the checkpoint; geg 0 = guard off)')
    ap.add_argument('--eps', type=float, default=1e-6, help='cosine epsilon (FineRefine2 default 1e-6)')
    ap.add_argument('--smooth', default='', help='r,sigma,tau,deg[,dky,dkx]: correction smoothing (overrides the checkpoint; r 0 = off)')
    ap.add_argument('--prot', type=float, default=1.0, help='round 25: no-decrease protection fraction in (0, 1] (1 = every pixel of an edge '
                    'window, as before); < 1 writes a version-3 file (header extension float 0), which builds before round 25 refuse')
    ap.add_argument('--value-smoothing', action='store_true', help='round 27: VALUE smoothing (the corrected map d0 + c is smoothed, '
                    'guided by itself; header float 5 = -tau): writes a VERSION-5 file (the version-4 layout), which builds before round 27 refuse')
    ap.add_argument('--corr-lattice', default='', help='round 26: cy,cx = the CORRECTION lattice of a two-level lattice file (each the '
                    'net lattice step of the checkpoint or twice it, at most 4; ctx2 heads): the last 3x3 head layer, h1 and h2 only at the '
                    'pixels y %% cy == 0, x %% cx == 0. Absent or equal to the net lattice: the file as before')
    a = ap.parse_args()
    import numpy as np
    import torch
    cfg, sd, meta = load_cfg_state(a.checkpoint)
    # options of the round-26 nets that NO kernel implements: the tensors have the shapes of a supported form, so a file written without
    # them would silently run another function (the round-24 hazard)
    if cfg.get('hd3'):
        raise SystemExit(f"export_refine: cfg hd3 {cfg['hd3']} (FineRefine10: the second 3x3 head layer dilated by 3; the cfg's hdil is "
                         f"{cfg.get('hdil')}) is not supported by src/fine_refine.cu: no kernel implements it (dilation 1 or 2 only)")
    dyx = None                                                                 # the second 3x3 layer's own dilation pair (cfg hdyx)
    if cfg.get('hdyx') is not None:
        # ONE use has kernels: FineRefine11's 2 x 1 block head (cfg by 2 / bx 1) with hdyx [1, 2] on the ctx2 forms mid 16 / midb 32 and
        # mid 32 / midb 32 (hdil 1, no third layer); every other cfg with hdyx is refused by name
        hv = cfg['hdyx']
        pair = tuple(int(x) for x in hv) if isinstance(hv, (list, tuple)) and len(hv) == 2 else None
        isblk = 'by' in cfg or 'bx' in cfg
        blk21 = isblk and (int(cfg.get('by', 2)), int(cfg.get('bx', 2))) == (2, 1) and not any(k in cfg for k in ('ry', 'sy', 'sx')) and \
            (int(cfg.get('laty', 1) or 1), int(cfg.get('latx', 1) or 1)) == (1, 1)
        mid_ = int(cfg.get('mid', 32)); midb_ = int(cfg.get('midb', 0) or 0) or mid_
        form_ok = cfg.get('head') == 'ctx' and int(cfg.get('head2', 0) or 0) == 1 and (mid_, midb_) in ((16, 32), (32, 32)) and \
            int(cfg.get('hdil', 1) or 1) == 1 and not int(cfg.get('head3', 0) or 0)
        if not (pair == (1, 2) and blk21 and form_ok):
            has = (f"the block {int(cfg.get('by', 2))} x {int(cfg.get('bx', 2))}" if isblk else 'no block head (no cfg by / bx: FineRefine10)') + \
                ''.join(f', cfg {k} {cfg[k]}' for k in ('laty', 'latx', 'ry', 'sy', 'sx') if k in cfg) + \
                f", head '{cfg.get('head')}', head2 {cfg.get('head2')}, mid {mid_}, midb {midb_}, hdil {cfg.get('hdil')}, head3 {cfg.get('head3')}"
            raise SystemExit(f"export_refine: cfg hdyx {cfg['hdyx']} (the second 3x3 head layer with its own (dy, dx) dilation; the cfg's "
                             f"hdil is {cfg.get('hdil')}) is not supported by src/fine_refine.cu for this net: its kernels implement hdyx "
                             "[1, 2] ONLY, and only on the 2 x 1 block head (FineRefine11, cfg by 2 / bx 1) with head 'ctx', head2 1, mid "
                             f'16 or 32, midb 32, hdil 1, no head3; the checkpoint has {has}')
        dyx = pair
    hyb = 'ry' in cfg                                                          # round 26 FineRefine13 row-lattice S2D head (cfg ry, sx)
    ry, hsx = (int(cfg.get('ry', 2)), int(cfg.get('sx', 2))) if hyb else (1, 1)   # (FineRefine13's defaults)
    if hyb and 'sy' in cfg:
        raise SystemExit(f"export_refine: cfg ry {cfg['ry']} together with cfg sy {cfg['sy']} is neither a FineRefine13 (ry, sx) nor a "
                         'FineRefine12 (sy, sx) configuration')
    if hyb and (ry, hsx) != (2, 2):
        raise SystemExit(f"export_refine: cfg ry {ry} / sx {hsx} (FineRefine13, the row-lattice S2D head with blocks of {ry} x {hsx} "
                         'pixels) is not supported by src/fine_refine.cu: its kernels implement ry 2, sx 2 only')
    s2d = not hyb and ('sy' in cfg or 'sx' in cfg)                             # round 26 FineRefine12 S2D block head (cfg sy / sx)
    sy, sx = (int(cfg.get('sy', 2)), int(cfg.get('sx', 1))) if s2d else (1, 1)   # (FineRefine12's defaults)
    if s2d and (sy, sx) not in ((2, 2), (2, 1)):
        raise SystemExit(f"export_refine: cfg sy {sy} / sx {sx} (FineRefine12, the S2D block head with blocks of {sy} x {sx} pixels) is not "
                         'supported by src/fine_refine.cu: its kernels implement the blocks 2 x 2 and 2 x 1 only')
    enc, C, K, span, head = cfg['enc'], int(cfg['C']), int(cfg['K']), float(cfg['span']), cfg['head']
    mid, dwk = int(cfg.get('mid', 32)), int(cfg.get('dwk', 3))
    amp = float(span if cfg.get('amp') is None else cfg['amp'])
    geg, gky, gkx = float(cfg.get('geg', 0.0)), int(cfg.get('gky', 3)), int(cfg.get('gkx', 3))
    if a.guard:
        g = a.guard.split(',')
        geg, gky, gkx = float(g[0]), int(g[1]), int(g[2])
    smr, sms, smt = int(cfg.get('smr', 0)), float(cfg.get('sms', 1.5)), float(cfg.get('smt', 0.1))
    deg, dky, dkx = float(cfg.get('deg', 0.0)), int(cfg.get('dky', 5)), int(cfg.get('dkx', 9))
    if a.smooth:
        s = a.smooth.split(',')
        smr, sms, smt, deg = int(s[0]), float(s[1]), float(s[2]), float(s[3])
        if len(s) >= 6:
            dky, dkx = int(s[4]), int(s[5])
    laty, latx = int(cfg.get('laty', 1) or 1), int(cfg.get('latx', 1) or 1)   # round 26 FineRefine10 lattice (absent / 1: none)
    blk = 'by' in cfg or 'bx' in cfg                                           # round 26 FineRefine11 block head (cfg by / bx)
    by, bx = (int(cfg.get('by', 2)), int(cfg.get('bx', 2))) if blk else (1, 1)   # (FineRefine11's defaults)
    nb = by * bx
    if s2d:
        if blk or laty != 1 or latx != 1:
            raise SystemExit(f"export_refine: cfg sy {sy} / sx {sx} (FineRefine12, the S2D block head) together with a lattice (laty {laty}, "
                             f"latx {latx}) or a block head (cfg by {cfg.get('by')} / bx {cfg.get('bx')}) is not supported: it is not a "
                             f"FineRefine12 configuration")
        if a.corr_lattice:
            raise SystemExit('export_refine: --corr-lattice does not apply to an S2D block head (its correction is dense)')
    if hyb:
        if blk or laty != 1 or latx != 1:
            raise SystemExit(f"export_refine: cfg ry {ry} / sx {hsx} (FineRefine13, the row-lattice S2D head) together with a lattice (laty "
                             f"{laty}, latx {latx}) or a block head (cfg by {cfg.get('by')} / bx {cfg.get('bx')}) is not supported: it is "
                             f"not a FineRefine13 configuration")
        if a.corr_lattice:
            raise SystemExit('export_refine: --corr-lattice does not apply to a row-lattice S2D head (its correction is dense)')
    nbo = ry * hsx if hyb else (sy * sx if s2d else nb)                        # pixels per block = (delta, gate) pairs of h2
    if blk:
        if laty != 1 or latx != 1:
            raise SystemExit(f'export_refine: a block head (by {by}, bx {bx}) with a lattice (laty {laty}, latx {latx}) is not a '
                             f'FineRefine11 configuration')
        if (by, bx) not in ((2, 1), (1, 2), (2, 2), (4, 1), (1, 4)):
            raise SystemExit(f'export_refine: block {by} x {bx} is not supported by src/fine_refine.cu (2 or 4 pixels per block: 2x1, 1x2, '
                             f'2x2, 4x1, 1x4; the block cues use the z record\'s three free slots)')
        if a.corr_lattice:
            raise SystemExit('export_refine: --corr-lattice does not apply to a block head (its correction is dense)')
    if laty not in (1, 2, 4) or latx not in (1, 2, 4):
        raise SystemExit(f'export_refine: lattice laty {laty} / latx {latx} is not supported by src/fine_refine.cu (steps 1, 2 or 4)')
    cy, cx = laty, latx                                                        # the correction lattice (two-level: coarser than the net's)
    if a.corr_lattice:
        try:
            cy, cx = (int(v) for v in a.corr_lattice.split(','))
        except ValueError:
            raise SystemExit(f"export_refine: --corr-lattice must be cy,cx (two integers), got '{a.corr_lattice}'")
        if cy not in (laty, 2 * laty) or cx not in (latx, 2 * latx) or cy > 4 or cx > 4:
            raise SystemExit(f'export_refine: --corr-lattice {cy},{cx} is not supported by src/fine_refine.cu for this net (lattice laty '
                             f'{laty}, latx {latx}): cy must be {laty}' + (f' or {2 * laty}' if 2 * laty <= 4 else '') + f', cx {latx}'
                             + (f' or {2 * latx}' if 2 * latx <= 4 else '') + ' (the net lattice step or twice it, at most 4)')
    two = (cy, cx) != (laty, latx)                                             # a two-level lattice file
    netlat = laty > 1 or latx > 1
    lat = cy > 1 or cx > 1                                                     # lattice mode: the raw correction on a lattice
    lname = (f'a lattice net (laty {laty}, latx {latx})' if not two else
             f'a two-level lattice (net laty {laty}, latx {latx}; correction lattice {cy}, {cx})')
    if blk:                                                                    # the dense smoothing kernels; smoothing and guard as a lattice
        lname = f'a block head (by {by}, bx {bx})'
        if not 1 <= smr <= 3:
            raise SystemExit(f'export_refine: {lname} needs the correction smoothing with r 1..3 (the block kernels write the raw correction '
                             f'only): pass --smooth r,sigma,tau,deg[,dky,dkx] (deployment 2,1.5,0.1,0.3), got r {smr}')
        if 0.0 < geg < 1.0:
            raise SystemExit(f'export_refine: {lname} needs the edge guard off, the configuration has geg {geg}: pass --guard 0,3,3 (the '
                             f'block kernels do not evaluate the guard)')
    if s2d:                                                                    # the dense smoothing kernels; smoothing and guard as a block head
        lname = f'an S2D block head (sy {sy}, sx {sx})'
        if not 1 <= smr <= 3:
            raise SystemExit(f'export_refine: {lname} needs the correction smoothing with r 1..3 (its kernels write the raw correction '
                             f'only): pass --smooth r,sigma,tau,deg[,dky,dkx] (deployment 2,1.5,0.1,0.3), got r {smr}')
        if 0.0 < geg < 1.0:
            raise SystemExit(f'export_refine: {lname} needs the edge guard off, the configuration has geg {geg}: pass --guard 0,3,3 (its '
                             f'kernels do not evaluate the guard)')
    if hyb:                                                                    # the dense smoothing kernels; smoothing and guard as a block head
        lname = f'a row-lattice S2D head (ry {ry}, sx {hsx})'
        if not 1 <= smr <= 3:
            raise SystemExit(f'export_refine: {lname} needs the correction smoothing with r 1..3 (its kernels write the raw correction '
                             f'only): pass --smooth r,sigma,tau,deg[,dky,dkx] (deployment 2,1.5,0.1,0.3), got r {smr}')
        if 0.0 < geg < 1.0:
            raise SystemExit(f'export_refine: {lname} needs the edge guard off, the configuration has geg {geg}: pass --guard 0,3,3 (its '
                             f'kernels do not evaluate the guard)')
    if not 0 <= smr <= (4 if lat else 3) or (smr > 0 and sms <= 0) or (deg > 0 and not (dky % 2 == 1 and dkx % 2 == 1 and dky <= 15 and dkx <= 15)):
        raise SystemExit(f'export_refine: smoothing not supported: r {smr} sigma {sms} tau {smt} deg {deg} {dky}x{dkx}'
                         + (' (lattice nets: r 1..4)' if lat else ''))
    if lat and smr < 1:
        raise SystemExit(f'export_refine: {lname} needs the correction smoothing, which brings the lattice '
                         f'correction to every pixel: pass --smooth r,sigma,tau,deg[,dky,dkx] with r 1..4 (round-26 deployment 2,1.5,0.1,0.3)')
    if lat and 0.0 < geg < 1.0:
        raise SystemExit(f'export_refine: {lname} needs the edge guard off, the configuration has geg {geg}: '
                         f'pass --guard 0,3,3 (the lattice kernels do not evaluate the guard)')
    if smr == 0:
        sms = smt = deg = 0.0; dky = dkx = 0
    J = int(math.ceil(2 * span - 1e-9)) + 2
    offs = torch.linspace(-span, span, K).numpy().astype(np.float32)           # FineRefine2's buffer (float32, CPU)
    if head == 'dw' and mid != 32:
        raise SystemExit(f'export_refine: dw heads support mid (head width) 32 only in src/fine_refine.cu, the checkpoint has mid {mid}')
    head2 = int(cfg.get('head2', 0) or 0)                                      # round 24 FineRefine4 head2: second 3x3 layer -> 'ctx2'
    midb = int(cfg.get('midb', 0) or 0) or mid                                 # round 24 FineRefine6 forms (absent: midb = mid, hdil 1,
    hdil, head3 = int(cfg.get('hdil', 1) or 1), int(cfg.get('head3', 0) or 0)  # head3 0)
    if (midb, hdil, head3) != (mid, 1, 0) and not head2:
        raise SystemExit(f'export_refine: midb {midb} / hdil {hdil} / head3 {head3} need head2 1 (FineRefine6), the checkpoint has head2 {head2}')
    form2 = bool(head2) and (mid, midb, hdil, head3) not in ((16, 16, 1, 0), (32, 32, 1, 0))   # a version-2 ctx2 form
    if head2 and (mid, midb, hdil, head3) not in C2FORMS:
        raise SystemExit(f'export_refine: ctx2 form mid {mid} / midb {midb} / hdil {hdil} / head3 {head3} is not supported by '
                         f'src/fine_refine.cu (supported (mid, midb, hdil, head3): {", ".join(str(f) for f in C2FORMS)})')
    if enc not in ('rgb', 'grey') or head not in ('mlp', 'ctx', 'dw') or (mid not in (16, 32) and not (head2 and mid == 24)) or \
            C not in (16, 24) or not 2 <= K <= 16 or J > 6:
        raise SystemExit(f'export_refine: configuration not supported by src/fine_refine.cu: {cfg}')
    agg = cfg.get('agg', '') or ''                                             # round 24 FineRefine4 extras
    if agg not in ('', 'soft'):
        raise SystemExit(f"export_refine: agg '{agg}' (the K box-averaged cosines as extra head inputs) is not supported by "
                         f"src/fine_refine.cu; only agg 'soft' (2 aggregated cues) is")
    if int(cfg.get('cellcue', 0) or 0):
        raise SystemExit('export_refine: cellcue (cues from F7\'s quarter cells) is not supported by src/fine_refine.cu (the stage does not '
                         'receive the cells)')
    if head2 not in (0, 1) or (head2 and head != 'ctx'):
        raise SystemExit(f"export_refine: head2 {head2} with head '{head}' is not supported by src/fine_refine.cu (head2 1 needs head "
                         f"'ctx' = the 'ctx2' head)")
    if int(cfg.get('aggk2', 0) or 0):                                          # round 24 FineRefine5 extras (0 = unused: accepted)
        raise SystemExit(f"export_refine: aggk2 {cfg['aggk2']} (FineRefine5: a second aggregation window, 2 more cues) is not supported "
                         f"by src/fine_refine.cu")
    if float(cfg.get('bil', 0.0) or 0.0) > 0:
        raise SystemExit(f"export_refine: bil {cfg['bil']} (FineRefine5: bilateral aggregation) is not supported by src/fine_refine.cu "
                         f"(box aggregation only)")
    aggk, beta = (int(cfg.get('aggk', 9)), float(cfg.get('beta', 8.0))) if agg == 'soft' else (0, 0.0)
    if aggk and not (aggk % 2 == 1 and 1 <= aggk <= 9 and K + NX + 2 <= 24 and 0 < beta < float('inf')):
        raise SystemExit(f'export_refine: aggregated cues not supported: aggk {aggk} (odd, <= 9), K {K} (<= 14), beta {beta} (> 0)')
    if lat and (head != 'ctx' or aggk):
        raise SystemExit(f"export_refine: {lname} needs head 'ctx' (with or without head2) and no "
                         f"aggregated cues, the checkpoint has head '{head}'" + (f', agg soft {aggk}x{aggk}' if aggk else ''))
    if blk and (head != 'ctx' or aggk):
        raise SystemExit(f"export_refine: {lname} needs head 'ctx' (with or without head2) and no aggregated cues, the checkpoint has "
                         f"head '{head}'" + (f', agg soft {aggk}x{aggk}' if aggk else ''))
    if s2d and (head != 'ctx' or not head2 or (mid, midb, hdil, head3) != (16, 32, 1, 0) or aggk):
        raise SystemExit(f"export_refine: {lname} is supported by src/fine_refine.cu only with head 'ctx', head2 1 and the form mid 16 / "
                         f"midb 32 (hdil 1, head3 0) without aggregated cues; the checkpoint has head '{head}', head2 {head2}, mid {mid}, "
                         f"midb {midb}, hdil {hdil}, head3 {head3}" + (f', agg soft {aggk}x{aggk}' if aggk else ''))
    if hyb and (head != 'ctx' or not head2 or (mid, midb, hdil, head3) not in ((16, 32, 1, 0), (32, 32, 1, 0)) or aggk):
        raise SystemExit(f"export_refine: {lname} is supported by src/fine_refine.cu only with head 'ctx', head2 1 and the forms mid 16 / "
                         f"midb 32 and mid 32 / midb 32 (hdil 1, head3 0) without aggregated cues; the checkpoint has head '{head}', head2 "
                         f"{head2}, mid {mid}, midb {midb}, hdil {hdil}, head3 {head3}" + (f', agg soft {aggk}x{aggk}' if aggk else ''))
    if hyb and K + ry - 1 > 16:
        raise SystemExit(f'export_refine: {lname} needs K + ry - 1 <= 16 (the block cues follow the cosines in the z record), K is {K}')
    if blk and K + nb - 1 > 16:
        raise SystemExit(f'export_refine: {lname} needs K + by bx - 1 <= 16 (the block cues follow the cosines in the z record), K is {K}')
    if two and not head2:
        raise SystemExit(f"export_refine: {lname} needs a ctx2 head (head 'ctx' with head2 1: the strided layer is the last of its 3x3 "
                         f"layers), the checkpoint has head '{head}' with head2 {head2}")
    hname = 'ctx2' if head2 else head                                          # the kernels' head type
    cin, kh = (12 if enc == 'rgb' else 4), (3 if head == 'ctx' else 1)
    want = [('enc.0.weight', (C, cin, 3, 3)), ('enc.0.bias', (C,)), ('enc.2.weight', (C, C, 1, 1)), ('enc.2.bias', (C,)),
            ('h0.weight', (mid, hsx * (K + NX + ry - 1) if hyb else (nbo * (K + NX) if s2d else K + NX + (2 if aggk else 0) + nb - 1), kh, kh)),
            ('h0.bias', (mid,))]
    if head == 'dw':
        want += [('hd.weight', (mid, 1, dwk, dwk)), ('hd.bias', (mid,))]
    if head2 and head3:                                                        # FineRefine6 head3: h0b = Sequential(conv, ReLU, conv)
        want += [('h0b.0.weight', (midb, mid, 3, 3)), ('h0b.0.bias', (midb,)), ('h0b.2.weight', (midb, midb, 3, 3)), ('h0b.2.bias', (midb,))]
    elif head2:
        want += [('h0b.weight', (midb, mid, 3, 3)), ('h0b.bias', (midb,))]
    want += [('h1.weight', (midb, midb, 1, 1)), ('h1.bias', (midb,)), ('h2.weight', (2 * nbo, midb, 1, 1)), ('h2.bias', (2 * nbo,))]
    extra = set(sd) - {k for k, _ in want}
    if extra:
        raise SystemExit(f'export_refine: unexpected parameters {sorted(extra)}')
    missing = [k for k, _ in want if k not in sd]
    if missing:
        raise SystemExit(f'export_refine: parameters missing in the checkpoint: {missing}')
    parts = []
    for k, shp in want:
        v = sd[k]
        if tuple(v.shape) != shp:
            raise SystemExit(f'export_refine: {k} has shape {tuple(v.shape)}, expected {shp}')
        parts.append(np.ascontiguousarray(v, np.float32).reshape(-1))
    w = np.concatenate(parts)
    if not 0.0 < a.prot <= 1.0:
        raise SystemExit(f'export_refine: --prot must be in (0, 1], got {a.prot}')
    v3 = a.prot < 1.0
    if v3 and not (smr > 0 and deg > 0):
        raise SystemExit('export_refine: --prot < 1 needs the correction smoothing with the no-decrease test (r > 0, deg > 0)')
    version = 4 if (lat or blk or s2d or hyb) else (3 if v3 else (2 if form2 else 1))   # 4: a lattice net / block head / S2D block head /
                                                                               # row-lattice S2D head (the extension carries prot + lattice / block)
    ints = [version, 0 if enc == 'rgb' else 1, C, K, J, ('mlp', 'ctx', 'dw', 'ctx2').index(hname), dwk, mid, gky, gkx, int(w.size),
            smr, dky, dkx, aggk, (midb | hdil << 8 | head3 << 12) if form2 else 0]
    flts = [span, amp, a.eps, geg, sms, smt, deg, beta] + list(np.pad(offs, (0, 16 - K)))
    ext = struct.pack('<8f', a.prot, *([0.0] * 7)) if v3 else b''              # version 3: the header extension (prot, 7 reserved zeros)
    if lat:                                                                     # version 4: (prot, laty, latx, cy, cx, 3 reserved zeros);
        ext = struct.pack('<8f', a.prot, float(laty), float(latx), float(cy) if two else 0.0, float(cx) if two else 0.0, 0.0, 0.0, 0.0)
        # (cy, cx = 0, 0 = "the net lattice": the one-level files keep their bytes)
    if blk:                                                                     # version 4, block head: (prot, by, bx, 0, 0, 1, 0, 0);
        # floats 6, 7 = the second 3x3 layer's dilation pair (dy, dx) of a cfg-hdyx net ((1, 2) on the block 2 x 1), else 0, 0
        ext = struct.pack('<8f', a.prot, float(by), float(bx), 0.0, 0.0, 1.0, float(dyx[0]) if dyx else 0.0, float(dyx[1]) if dyx else 0.0)
    if s2d:                                                                     # version 4, S2D block head: (prot, sy, sx, 0, 0, 2, 0, 0)
        ext = struct.pack('<8f', a.prot, float(sy), float(sx), 0.0, 0.0, 2.0, 0.0, 0.0)
    if hyb:                                                                     # version 4, row-lattice S2D head: (prot, ry, sx, 0, 0, 3, 0, 0)
        ext = struct.pack('<8f', a.prot, float(ry), float(hsx), 0.0, 0.0, 3.0, 0.0, 0.0)
    if a.value_smoothing:                                                       # round 27: version 5 = the version-4 layout + value smoothing
        if not (smr > 0 and smt > 0):
            raise SystemExit('export_refine: --value-smoothing needs the correction smoothing (r > 0, tau > 0)')
        if not ext:                                                             # versions 1 / 2: the extension (prot, no lattice / block)
            ext = struct.pack('<8f', a.prot, *([0.0] * 7))
        ints[0] = 5; flts[5] = -abs(smt)
    blob = MAGIC + struct.pack('<16i', *ints) + struct.pack('<24f', *flts) + ext + w.astype('<f4').tobytes()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out + '.tmp', 'wb') as f:
        f.write(blob)
    os.replace(a.out + '.tmp', a.out)
    md5 = hashlib.md5(blob).hexdigest()
    info = dict(file=os.path.basename(a.out), md5=md5, bytes=len(blob), checkpoint=os.path.abspath(a.checkpoint), checkpoint_meta=meta,
                enc=enc, C=C, K=K, span=span, J=J, head=hname, dwk=dwk if head == 'dw' else None, mid=mid, amp=amp, eps=a.eps, geg=geg, gky=gky,
                gkx=gkx, smr=smr, sms=sms, smt=smt, deg=deg, dky=dky, dkx=dkx, offsets=[float(x) for x in offs], weights=int(w.size), licence='CC BY-NC 4.0 (S2M2-derived pipeline, MODEL_LICENSE.md)')
    if aggk:                                                                    # (no new keys for files without aggregated cues)
        info.update(agg='soft', aggk=aggk, beta=beta)
    if head2:                                                                   # (nor for files without the ctx2 head)
        info.update(head2=1)
    if form2:                                                                   # (nor for the version-1 ctx2 forms 16/16, 32/32)
        nin = hsx * (K + NX + ry - 1) if hyb else (nbo * (K + NX) if s2d else K + NX + (2 if aggk else 0) + nb - 1)
        info.update(version=2, midb=midb, hdil=hdil, head3=head3, form=form_text(mid, midb, hdil, head3, nin, 2 * nbo, dyx),
                    head_macs_per_px=head_macs(mid, midb, head3, nin, 2 * nbo))
    if v3:                                                                      # (no new keys for files without the extension)
        info.update(version=3, prot=a.prot)
    if lat and not two:                                                         # (nor for files without a lattice)
        info.update(version=4, prot=a.prot, laty=laty, latx=latx, compact_grid=[224 // laty, 288 // latx],
                    lattice='head on the compact grid H / laty x W / latx (the 3x3 head layers of the net are dilated by (laty, latx)); '
                            'lattice smoothing brings the correction to every pixel; edge guard not evaluated')
    if blk:
        if 'head_macs_per_px' in info:                                          # (the head runs once per block)
            info['head_macs_per_block'] = info.pop('head_macs_per_px')
        info.update(version=4, prot=a.prot, by=by, bx=bx, compact_grid=[224 // by, 288 // bx], block_cues=nb - 1, h2_outputs=2 * nb,
                    block='features and head on the compact grid H / by x W / bx; h0 reads nb - 1 block cues (clamped disparity '
                          'differences of the block\'s other pixels) after the 8 cues; h2 gives (delta, gate) for every pixel of the '
                          'block; dense correction, smoothing without a lattice; edge guard not evaluated')
        if dyx:                                                                 # (no new keys for the block files before)
            info.update(hdyx=list(dyx), second_layer=f'3x3 ({mid} -> {midb}) dilated by (dy, dx) = ({dyx[0]}, {dyx[1]}) on the compact '
                        f'grid (zero padding ({dyx[0]}, {dyx[1]}) there); extension floats 6, 7 = {dyx[0]}, {dyx[1]}')
    if s2d:
        info['head_macs_per_block'] = info.pop('head_macs_per_px')              # (the head runs once per block)
        info['form'] = info['form'].replace('3x3 (', f'3x3 on blocks of {sy} x {sx} pixels = {3 * sy} x {3 * sx} stride ({sy}, {sx}) (', 1)
        info.update(version=4, prot=a.prot, sy=sy, sx=sx, compact_grid=[224 // sy, 288 // sx], h2_outputs=2 * nbo,
                    s2d='cosines and cues of every pixel (features without a lattice); head on the compact grid H / sy x W / sx: h0 '
                        'reads the sy sx z records of each block of a 3x3 block neighbourhood (channel (iy sx + ix) (K + 8) + c), zero '
                        'padding on the compact grid; h2 gives (delta, gate) for every pixel of the block; dense correction, smoothing '
                        'without a lattice; edge guard not evaluated')
    if hyb:                                                                     # (the head runs once per block; form 32 / 32 has no form word)
        nin = hsx * (K + NX + ry - 1)
        info.pop('head_macs_per_px', None)
        info.update(version=4, prot=a.prot, ry=ry, sx=hsx, midb=midb, compact_grid=[224 // ry, 288 // hsx], z_grid=[224 // ry, 288],
                    block_cues=ry - 1, h2_outputs=2 * nbo, head_macs_per_block=head_macs(mid, midb, 0, nin, 2 * nbo),
                    form=form_text(mid, midb, 1, 0, nin, 2 * nbo).replace(
                        '3x3 (', f'3x3 on {hsx} z records side by side = 3 x {3 * hsx} stride (1, {hsx}) on the row-compact z grid (', 1),
                    row_lattice='cosines and cues at the pixels of the lattice rows y % ry == 0 (the features of a ry x 1 block head, with '
                                'its ry - 1 block cues after the 8 cues); head on the compact grid H / ry x W / sx: h0 reads the sx z records '
                                'of each cell of a 3x3 neighbourhood (channel ix (K + 8 + ry - 1) + c), zero padding on the compact grid; h2 '
                                'gives (delta, gate) for every pixel of the ry x sx block; dense correction, smoothing without a lattice; '
                                'edge guard not evaluated')
    if two:
        info.update(version=4, prot=a.prot, laty=laty, latx=latx, compact_grid=[224 // laty, 288 // latx], corr_laty=cy, corr_latx=cx,
                    correction_grid=[224 // cy, 288 // cx],
                    lattice='two-level: features and the first 3x3 head layer(s) on the net grid H / laty x W / latx'
                            + (' (the 3x3 head layers of the net are dilated by (laty, latx))' if netlat else ' (every pixel: a net without '
                               'a lattice)') + f'; the last 3x3 head layer strided by ({cy // laty}, {cx // latx}), h1 and h2 only at the '
                            'correction-lattice pixels y % corr_laty == 0, x % corr_latx == 0; lattice smoothing (corr_laty, corr_latx) '
                            'brings the correction to every pixel; edge guard not evaluated')
    jp = os.path.splitext(a.out)[0] + '.json'
    with open(jp, 'w') as f:
        if a.value_smoothing:                                                       # round 27 (after the version-4 keys)
            info.update(version=5, value_smoothing=1, prot=a.prot)
        json.dump(info, f, indent=1)
    print(f'export_refine: {a.out} ({len(blob)} bytes, md5 {md5}): enc {enc} C{C} K{K} span {span} head {hname}'
          f'{dwk if head == "dw" else ""} mid {mid} guard {geg} {gky}x{gkx}; smoothing r {smr} sigma {sms} tau {smt} deg {deg} {dky}x{dkx}; '
          + (f'aggregated cues soft {aggk}x{aggk} beta {beta}; ' if aggk else '')
          + (f'version 2 ctx2 form: {info["form"]}; ' if form2 else '')
          + (f'version 3: no-decrease protection {a.prot}; ' if v3 and not lat and not blk and not s2d and not hyb else '')
          + (f'VERSION 4: lattice {laty} x {latx} (y x x), no-decrease protection {a.prot}; ' if lat and not two else '')
          + (f'VERSION 4: TWO-LEVEL lattice, net {laty} x {latx}, correction {cy} x {cx} (y x x), no-decrease protection {a.prot}; '
             if two else '')
          + (f'VERSION 4: BLOCK head {by} x {bx} (y x x), {nb - 1} block cue(s), h2 with {2 * nb} outputs, '
             + (f'second 3x3 layer dilated by ({dyx[0]}, {dyx[1]}) on the compact grid (extension floats 6, 7), ' if dyx else '')
             + f'no-decrease protection {a.prot}; ' if blk else '')
          + (f'VERSION 4: S2D BLOCK head {sy} x {sx} (y x x), h0 with {nbo * (K + NX)} inputs, h2 with {2 * nbo} outputs, no-decrease '
             f'protection {a.prot}; ' if s2d else '')
          + (f'VERSION 4: ROW-LATTICE S2D head {ry} x {hsx} (y x x), h0 with {hsx * (K + NX + ry - 1)} inputs ({hsx} z records of '
             f'{K + NX + ry - 1} values), h2 with {2 * nbo} outputs, no-decrease protection {a.prot}; ' if hyb else '') + jp)


if __name__ == '__main__':
    sys.dont_write_bytecode = True
    main()
