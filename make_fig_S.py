"""Figure 2: S = {f(v/2,u/2) : f(u,v) = 0}, with the curves |u| = 4^k
and the zeros of u, where (u, v) = M^{-1} K(w, 0) is the zero of f
over w in S; below, three magnifications of the corner of S at its
right end w_+ on the real axis.  With --modulus v it draws |v| = 4^k
and the zeros of v instead (not used in the paper).

The lower panels show w_+ + s*[-1/4, 1]^2 for the scales
s = lambda_u^-7, lambda_u^-8, lambda_u^-9, where lambda_u =
(3 + sqrt 13)/4 is the unstable eigenvalue of P at its saddle point
q = (3/4, 3/8).  The boundary of S repeats from panel to panel, and
the curves |u| = 4^k repeat from the first to the third, with k
larger by 1.  The lower panels share one colour scale for log|u|, so
the third is the first shifted one step toward yellow.  Their ticks
give Re w (w_+ and w_+ + lambda_u^-p) and Im w (0 and lambda_u^-p).

S, u and v come from the forward route (fnum.K_w_grid) by escape testing
on a 1600^2 grid above and a 701^2 grid in each lower panel; zeros are
refined by secant steps on w -> u(w) or v(w).  About 15 s.

    python make_fig_S.py [--modulus u|v] [--out FILE.pdf]
"""
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.gridspec import GridSpec
from matplotlib.patches import Circle
from scipy.ndimage import minimum_filter
import fnum
import common

L, N = common.GRID_L, common.GRID_N
BLUE, FILL, RED = '#1f4e9c', '#c9d7ee', '#c0392b'
VIR = plt.get_cmap('viridis')
TOP_CMAP = ListedColormap(VIR(np.linspace(0, .7, 256)))   # purple-green
LOW_CMAP = ListedColormap(VIR(np.linspace(0, .9, 256)))
LAM_U = (3 + 13**0.5)/4
POWERS = (7, 8, 9)                  # lower scales lambda_u^-7, -8, -9
LO, HI, NG = -0.25, 1.0, 701        # lower windows w_+ + s*[LO, HI]^2
TARGETS = ((0.0, 0.63), (-0.05, 0.35), (0.0, 0.63))  # label places


def circles(a):
    for r in (0.75, 1.25):
        a.add_patch(Circle((0, 0), r, fill=False, ls='--', lw=.7,
                           color='0.7'))


def fmt_frac(l):
    return f'{2**l:g}' if l >= 0 else f'1/{2**(-l):g}'


def top(a, c, modulus):
    """S on the square grid, with |u| = 4^k (or |v|), as in v1.4.0."""
    xs = np.linspace(-L, L, N)
    W = xs[None, :] + 1j*xs[::-1, None]
    inS, U, V, Lu, Lv = fnum.K_w_grid(W)
    L2 = (Lu, Lv)[c]
    Z = fnum.zeros_on_grid(xs, inS, L2, comp=c)
    other = np.array([fnum.uv_from_w(z)[1 - c] for z in Z])
    Z = np.where(abs(Z) < 1e-5, 0j, Z)        # the zero at 0

    ii = lambda v: np.clip(np.round((L - v.imag)/(2*L)*(N - 1))
                           .astype(int), 0, N - 1)
    jj = lambda v: np.clip(np.round((v.real + L)/(2*L)*(N - 1))
                           .astype(int), 0, N - 1)
    S = inS.astype(float)
    a.contourf(xs, xs[::-1], S, levels=[.5, 1.5], colors=[FILL])
    # |u| = 4^k = 1/16, ..., 256, or |v| = 4^k = 1/16, ..., 1024
    lv = np.arange(-4, 10 if c == 0 else 12, 2)
    cs = a.contour(xs, xs[::-1], L2, levels=lv, cmap=TOP_CMAP,
                   linewidths=.8)
    a.contour(xs, xs[::-1], S, levels=[.5], colors=[BLUE],
              linewidths=.8)
    circles(a)
    ray = (np.linspace(0.01, 1.0, 4000) if c == 0 else
           np.linspace(0.01, 1.1, 6000))*np.exp(1j*np.deg2rad(205))
    vals = L2[ii(ray), jj(ray)]
    pos = []
    for l in ([-4, -2, 0, 2, 4, 6] if c == 0 else [-4, -2, 0, 2, 4]):
        k = np.where(np.isfinite(vals[:-1]) & (vals[:-1] < l)
                     & (vals[1:] >= l))[0]
        if len(k):
            pos.append((ray[k[0]].real, ray[k[0]].imag))
    if c == 0:              # one more label, near a zero of u, |v| = 2.78
        inner = Z[abs(other) < 4]
        z0 = inner[np.argmin(abs(inner - (-0.7448 - 0.2711j)))]
        ray2 = z0 + np.linspace(0.002, 0.12, 2000)*np.exp(
            1j*np.deg2rad(225))
        v2 = L2[ii(ray2), jj(ray2)]
        k2 = np.where((v2[:-1] < 0) & (v2[1:] >= 0))[0]
        if len(k2):
            pos.append((ray2[k2[0]].real, ray2[k2[0]].imag))
    a.clabel(cs, fmt={l: fmt_frac(l) for l in lv}, fontsize=8,
             inline=True, inline_spacing=2, manual=pos)
    a.plot(Z.real, Z.imag, 'o', ms=1.6, color='0.2', zorder=4)
    a.set_title(r'$\mathbf{S}=\{f(z) : f(4z)=4f(z)\}$, with curves where '
                r'$|%s| = 4^k$' % modulus)
    a.set(xlim=(-1.52, 1.48), ylim=(-1.32, 1.32))
    a.set_aspect('equal')
    a.set_xlabel('Re $w$')
    a.set_ylabel('Im $w$')


def zeros_in_window(wp, s, g, inS, L2, c):
    """Zeros of u (or v) in the window w_+ + s*(g + i g): local minima
    of log2|u| on the grid, refined by secant steps (as
    fnum.zeros_on_grid), in window coordinates."""
    m = np.where(inS, L2, np.inf)
    i, j = np.where((m == minimum_filter(m, size=15)) & np.isfinite(m))
    out = []
    h = 1e-7*s
    for w in wp + s*(g[j] + 1j*g[i]):
        for _ in range(40):
            f0, f1 = fnum.comp_of(w, c), fnum.comp_of(w + h, c)
            if f0 is None or f1 is None or f1 == f0:
                break
            step = f0*h/(f1 - f0)
            w -= step
            if abs(step) < 1e-13*s:
                break
        f0 = fnum.comp_of(w, c)
        if f0 is not None and abs(f0) < 1e-9 and \
                all(abs(w - z) > 1e-6*s for z in out):
            out.append(w)
    return (np.array(out) - wp)/s


def label_pos(cs, target, loop=False):
    """Label positions: on the open curve passing nearest to target,
    and optionally on the largest closed loop (at its leftmost point)."""
    target = np.asarray(target)
    segs = [p for lv in cs.allsegs for p in lv if len(p) > 4]
    closed = lambda p: np.allclose(p[0], p[-1], atol=1e-6)
    dist = lambda p: np.hypot(*(p - target).T)
    cross = min([p for p in segs if not closed(p)],
                key=lambda p: dist(p).min())
    pos = [tuple(cross[np.argmin(dist(cross))])]
    if loop:
        lp = max([p for p in segs if closed(p)],
                 key=lambda p: np.ptp(p[:, 0]) + np.ptp(p[:, 1]))
        pos.append(tuple(lp[np.argmin(lp[:, 0])]))
    return pos


def bottom(axs, c):
    """Magnifications of the corner of S at w_+.  The curves are the
    same levels log2|u| = 2k in every panel, coloured on one scale."""
    wp = float(common.W_HI)
    g = np.linspace(LO, HI, NG)
    e0 = POWERS[0]
    norm = dict(vmin=6, vmax=6 + 2*len(POWERS) + 4)
    for j, (a, p) in enumerate(zip(axs, POWERS)):
        s = LAM_U**(-p)
        W = wp + s*(g[None, :] + 1j*g[:, None])
        inS, U, V, Lu, Lv = fnum.K_w_grid(W, maxit=1500)
        L2 = (Lu, Lv)[c]
        S = inS.astype(float)
        a.contourf(g, g, S, levels=[.5, 1.5], colors=[FILL])
        d = p - e0                      # log2|u| grows by d per panel
        lv = np.array([l for l in range(0, 60, 2) if 6 <= l - d <= 13])
        cs = a.contour(g, g, L2, levels=lv, cmap=LOW_CMAP,
                       linewidths=.7, **norm)
        a.contour(g, g, S, levels=[.5], colors=[BLUE], linewidths=.7)
        a.clabel(cs, fmt={l: '$4^{%d}$' % (l//2) for l in lv},
                 fontsize=9, inline=True, inline_spacing=2,
                 manual=label_pos(cs, TARGETS[j], loop=(j == 1)))
        Z = zeros_in_window(wp, s, g, inS, L2, c)
        a.plot(Z.real, Z.imag, 'o', ms=1.4, color='0.2', zorder=4)
        a.set_aspect('equal')
        a.set(xlim=(LO, HI), ylim=(LO, HI))
        tick = r'$\lambda_u^{-%d}$' % p
        a.set_xticks([0, 1], ['$w_+$', r'$w_++\lambda_u^{-%d}$' % p])
        a.set_yticks([0, 1], ['0', tick])
        a.tick_params(labelsize=9)


def main(out=None, modulus='u'):
    c = 'uv'.index(modulus)                    # 0 for u, 1 for v
    out = common.figure_path('fig_S' if c == 0 else 'fig_S_v', out)
    fig = plt.figure(figsize=(9, 11.9))
    gs = GridSpec(2, 3, height_ratios=[8.6, 3.0], hspace=.2,
                  wspace=.25, figure=fig)
    a = fig.add_subplot(gs[0, :])
    top(a, c, modulus)
    a.plot(float(common.W_HI), 0, '+', color=RED, ms=8, mew=1.2,
           zorder=5)
    bottom([fig.add_subplot(gs[1, j]) for j in range(3)], c)
    common.savefig(fig, out, dpi=130)


if __name__ == '__main__':
    p = common.parser(__doc__)
    p.add_argument('--modulus', choices=('u', 'v'), default='u',
                   help='draw |u| = 4^k (Figure 2) or |v| = 4^k')
    args = p.parse_args()
    main(args.out, args.modulus)
