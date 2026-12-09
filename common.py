"""Paths, figure saving, and the cache.

The cache (a plain .npy array, loadable with allow_pickle=False) lives
in cache/ and is recomputed when missing or when --recompute is given:

  cache/edges.npy      the real edges of {f > 0}: rows (side, L, xi),
                       side = +1 (upper edge, w > 0) or -1 (lower edge),
                       u = 4^L, xi = v/u - 1 at the zero (u, v) of f
"""
import argparse
from pathlib import Path
import numpy as np
import mpmath as mp
import matplotlib
matplotlib.use('Agg')
import fnum

ROOT = Path(__file__).resolve().parent
CACHE = ROOT/'cache'
FIGURES = ROOT/'figures'
FIG_SUFFIX = '_1209'          # date suffix of the figures in the paper

W_LO = '-0.99032708742948748318'      # ends of S on the real axis
W_HI = '0.85656537346597551055'
GRID_L, GRID_N = 1.08, 1600           # grid for S in Figures 2-4

# Lighter bold for the bold letters (Omega, K) in the legends of
# Figure 4: Inter SemiBold rather than DejaVu Sans Bold, with the
# other math glyphs unchanged.  Falls back to DejaVu Sans if Inter is
# not installed.
LIGHT_BOLD = {'mathtext.fontset': 'custom',
              'mathtext.rm': 'DejaVu Sans',
              'mathtext.it': 'DejaVu Sans:italic',
              'mathtext.sf': 'DejaVu Sans',
              'mathtext.cal': 'DejaVu Sans',
              'mathtext.bf': 'Inter:weight=600'}


def figure_path(stem, out=None):
    """figures/<stem><FIG_SUFFIX>.pdf unless out is given."""
    if out:
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        return Path(out)
    FIGURES.mkdir(exist_ok=True)
    return FIGURES/f'{stem}{FIG_SUFFIX}.pdf'


def savefig(fig, path, dpi):
    """Save as .pdf and .png without timestamps (deterministic)."""
    path = Path(path)
    fig.savefig(path, bbox_inches='tight',
                metadata={'CreationDate': None})
    fig.savefig(path.with_suffix('.png'), dpi=dpi, bbox_inches='tight')


def parser(doc, recompute=False):
    p = argparse.ArgumentParser(description=doc.splitlines()[0])
    p.add_argument('--out', help='output .pdf (a .png is written too)')
    if recompute:
        p.add_argument('--recompute', action='store_true',
                       help='recompute the cached curves in cache/')
    return p


# ------------------------------------------------------------------
# The real edges of {f > 0}: for real w in S, (u, v) = M^{-1} K(w, 0)
# is a real zero of f, and u increases from 0 to +inf as w runs from 0
# to either end of the real segment of S.  Each x = 4^L,
# 0 <= L <= 8, step 1/32, is hit by bisection on w at 60 digits
# (190 steps).  About 3 minutes.
# ------------------------------------------------------------------
def edge_data(recompute=False, step=1/32):
    path = CACHE/'edges.npy'
    if path.exists() and not recompute:
        return np.load(path, allow_pickle=False)
    rows = []
    with mp.workdps(60):
        for side, end in ((-1, mp.mpf(W_LO)), (1, mp.mpf(W_HI))):
            start = side*mp.mpf('1e-20')
            for L in np.arange(0.0, 8.0 + 1e-9, step):
                target = mp.mpf(4)**L
                lo, hi = start, end          # u increases toward end
                for _ in range(190):
                    mid = (lo + hi)/2
                    if fnum.uv_from_w(mid)[0] < target:
                        lo = mid
                    else:
                        hi = mid
                u, v = fnum.uv_from_w((lo + hi)/2)
                rows.append((side, L, float(v/u - 1)))
    D = np.array(rows)
    CACHE.mkdir(exist_ok=True)
    np.save(path, D)
    return D


# ------------------------------------------------------------------
# S on a grid.
# ------------------------------------------------------------------
def s_grid():
    """S on the GRID_N^2 grid of [-GRID_L, GRID_L]^2 (rows from the top):
    (xs, inS, U, V, log2|u|, log2|v|)."""
    xs = np.linspace(-GRID_L, GRID_L, GRID_N)
    return (xs,) + fnum.K_w_grid(xs[None, :] + 1j*xs[::-1, None])
