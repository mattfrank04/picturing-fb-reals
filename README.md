# picturing-fb-reals

Code for the paper *A Fatou–Bieberbach Definition of the Reals That Does Not
Come from Exponential Quotients* by Matthew Frank (preprint:
[arXiv:2612.11794](https://arxiv.org/abs/2612.11794); the version that
goes with this release is at
[doi:10.5281/zenodo.25024417](https://doi.org/10.5281/zenodo.25024417)).
It produces every figure in the paper and recomputes each numerical
claim in it; apart from the one certified enclosure below, these are
floating-point illustrations, labelled as numerical in the paper.  No
proof in the paper depends on the code.

The paper studies the unique entire function f on C^2 with

    f(u, v) = f(4u, 4v)/4 + f(2v, 2u)^2,   f(0,0) = 0,   Df(0,0) = (1,0),

and the set S = {f(u, v) : f(2v, 2u) = 0}, which satisfies
D(0, 3/4) ⊆ S ⊆ D(0, 5/4).

## Notation (as in the paper)

    (u, v) linearized coordinates,     (x, y) coordinates in the basin
    M(u, v) = (v/2, u/2),              M(x, y) = (y/2, x/2)  (7),
    M^2 = 1/4
    T(x, y) = (x, y + 2x^2),           P = M o T:
    P(x, y) = (x^2 + y/2, x/2),        P^{-1}(x, y) = (2y, 2x - 8y^2)
    B = basin of 0 under P,            K = lim M^{-n} P^n on B
    H = (f, g) = K^{-1},               g(z) = f(M^{-1} z)/2
    V_g = {g = 0} = H^{-1}(C x {0}),   f: V_g -> S biholomorphic,
                                       inverse w -> K(w, 0)
    V_f = M^{-1} V_g = {f = 0},        q = (3/4, 3/8), a saddle of P
    K^-, K^+ = points with bounded backward, forward orbits under P
    G^- = backward Green function,     A(t) = G^-(H(t, 0))
    Q^s = H o 4^{-s} o K (the flow)

Sets, written in bold in the paper, are plain capitals here.  The
paper's table of notation gives the general conventions.

The zero of f over w in S is (u, v) = M^{-1} K(w, 0), so that
f(u, v) = 0 and f(v/2, u/2) = w; Figure 1, in the (u, v)-plane, shows
the real zeros (u, v) and the points (v/2, u/2).  There is no internal
rescaling.

## Reproducing everything

With Python 3.13 (other recent versions should work):

    pip install -r requirements.txt
    python make_fig_contour.py     # Figure 1                     ~25 s
    python make_fig_S.py           # Figure 2                     ~15 s
    python make_fig_R.py           # Figure 3                      ~5 s
    python make_fig_growth.py      # Figure 4 (Sec. 6)          ~15 s
    python verify_growth.py        # certified, Sec. 6           ~1 s
    python claims.py               # every numerical claim        ~2 min
                                   #   (+2 min the first time, to
                                   #   fill cache/edges.npy)
    python -m pytest               # identities, as tests          ~1 s

The figures are written to `figures/` as `.pdf` (used in the paper) and
`.png`, with a date suffix set by `FIG_SUFFIX` in `common.py`, e.g.
`figures/fig_S_1209.pdf`; `--out FILE.pdf` writes elsewhere.  Outputs
are deterministic: rerunning a script on the same platform gives
byte-identical files with the pinned library versions; elsewhere, fonts
and system libraries may change the bytes but not the figures.  No
script uses absolute paths; each can be run from any directory.

## Certified computations

All the proofs in the paper, including those of Theorem 6.4 and
Theorem D, that (R; +, x, exp, f(., 0)) defines Z, can be checked by
hand; they show that the escape rate A(t) = G^-(H(t, 0)) is not
homogeneous on the negative axis (Lemma 6.3).  One computation is
nevertheless certified, in outward-rounded interval arithmetic
(mpmath's `iv` context, mpmath 1.4.1), to show how large the
oscillation is on the positive axis:

- `python verify_growth.py` prints certified enclosures
  [1.6912612, 1.7031209] and [2.9661487, 2.9714061] of A(t)/t on
  [1.37, 1.38] and [2.49, 2.51].  The script is self-contained, and
  its docstring states each step.  It is also run, on two short
  pieces, by the test `test_growth_on_axis_not_regular`.

Everything else in `claims.py`, and every figure, uses floating-point
or high-precision arithmetic without rigorous error bounds, and is
numerical evidence only.  Three sources of error matter: truncation of
the Taylor series of H near 0, which is negligible at the radius used;
loss of precision under backward iteration where f is small compared
with the intermediate values, as near its zeros at large |t|; and
points near the boundary of S or of the basin, which may neither
converge nor escape within the iteration limit and are then counted as
outside.

## Which script produces what

| Paper | Script |
|---|---|
| Figure 1 (contours of f; the real zeros (u, v) and the points (v/2, u/2)) | `make_fig_contour.py` |
| Figure 2 (S with the curves \|u\| = 4^k and the zeros of u; below, its corner at w_+ at three scales) | `make_fig_S.py` |
| (not in the paper) S with \|v\| = 4^k and the zeros of v | `make_fig_S.py --modulus v` |
| Figure 3 (the sets {x : exists m, nx - m in S}, n = 2, 4) | `make_fig_R.py` |
| Figure 4, Sec. 6 (H(t, 0) with level curves of G^- and K^- in the real plane; A(t)/\|t\| and T(r)/r, T the Nevanlinna characteristic of f(t, 0)) | `make_fig_growth.py` |
| Taylor coefficients (8) | `claims.py`, tests |
| Fig. 1, Sec. 2, Sec. 4.3: real segment (-0.9903, 0.8566) of S | `claims.py` |
| Sec. 2: max of f on [-3,3]^2 (about 1.85); numerical estimate 3.44401 of sup f on R^2 | `claims.py` |
| Fig. 2: 0.857 <= \|w\| <= 1.063 on the sampled boundary of S; Sec. 4.4: rays leave S once | `claims.py` |
| Fig. 1, Sec. 4.2: amplitude about 1.3e-4 of y/x - 1 on the real edges | `claims.py` |
| Sec. 5.3: v/u takes essentially all values on the zero curve V | `claims.py` |
| Sec. 6: certified G^-(H(t, 0))/t on two intervals of the positive axis; its range over a period on each axis | `verify_growth.py`, `claims.py`, tests |
| Sec. 4.2: about twelve digits (error scaled by max(1, \|f\|)) for \|z\| <= 10; spot checks of (2), (20), det DH = 1 | `claims.py` |
| Sec. 6, Remark 6.5: H(t, 0) in Y for 1.47 <= \|t\| <= 5.2; g(t, 0) has 8 zeros in \|t\| < 5; f(t, 0) has 16 zeros in \|t\| < r for 6 <= r <= 20 and 64 for 25 <= r <= 80 (argument principle on sampled circles) | `claims.py` |
| Sec. 6, Figure 4: Nevanlinna characteristic T(r) of f(t, 0): T(4r) - 4T(r) - 3 log 4 and T(r) + log 4 - (mean of A)/2 below 1e-4 for r >= 6; (T(r) + log 4)/r from about 1.355 to 1.685 | `claims.py` |
| Not in paper (cf. Sec. 7.6): test function f_E(t) = t E_{3,2}(1 - 8t^3)/E_{3,2}(1): T_fE(r)/r -> 3 sqrt 3/pi; ratio T_fE/T_f apparently eventually between 0.98 and 1.22 | `claims.py` |
| (2), P o H = H o M, K o H = id, (11), Q^-1(z/4) = T_0^-1 T_1^-1 z, symmetry, bounds on S | `tests/` |

`claims.py` prints each value computed next to the value stated in the
paper, with the section of the paper where it appears.  Claims
labelled `Not in paper` are further computations, not stated in the
current version of the paper; their reference values are printed as
`expected`.

## Files

- `fnum.py`: the mathematics, with functions named as in the paper:
  the maps `P`, `P_inv`, `M`, `M_inv`, `T`, `T_k_inv`, `sigma`;
  `taylor_coefficients` (recursion (11), exact or floating);
  `H`, `f`, `g` in double precision (Taylor series of degree 40 near 0
  with backward iteration, about 12 digits for |z| up to about 10,
  measured as error divided by max(1, |f|));
  `H_mp`, `f_mp` in multiprecision (the shear product (18)–(19));
  the forward route `K`, `K_w`, `K_w_mp`, `uv_from_w` (nan or None
  where the orbit escapes or is undetermined after maxit steps) and the
  vectorized escape test `K_w_grid`, `in_S`; the basin test `in_basin`,
  `unstable_branch` and the backward Green function `G_minus`.  This
  file is shared with `picturing-fb-dynamics` by copying (see *Related
  repository* below).
- `common.py`: paths, deterministic saving of figures, and the cache.
- `make_fig_*.py`: one script per figure.
- `claims.py`: every numerical claim of the paper.
- `verify_growth.py`: certified escape rates (Sec. 6), without `fnum`.
- `tests/test_identities.py`: pytest tests of the exact identities.

## Cache

`claims.py` uses one array in `cache/`, saved as a plain `.npy` file
(loadable with `allow_pickle=False`).  It is recomputed automatically
when missing, or with `--recompute`.  It is not part of the repository
(see `.gitignore`).

| File | Contents | Time to recompute |
|---|---|---|
| `edges.npy` | rows (side, L, y/x - 1) on the real edges of {f > 0} at x = 4^L, 0 <= L <= 8, step 1/32 (60 digits) | ~2 min |

## Related repository

The real dynamics pictured in the related paper *Log-Periodic
Oscillations toward the Edge of an Attracting Basin* (preprint:
[doi:10.5281/zenodo.25024410](https://doi.org/10.5281/zenodo.25024410))
are computed in the separate repository `picturing-fb-dynamics`.  The
two repositories are independent: neither imports from or depends on a
release of the other.
The module `fnum.py` is shared by copying; the two copies are identical
byte for byte, with SHA-256

    47f615c55410b81e212a824cfb01b35b3511bdd41d87b6132f4853cc2a9e12a4

and the file refers to no numbered result of either paper, so that it
can stay identical as the papers change.  To check, run
`sha256sum fnum.py` in each repository.

From version 1.4.0 on, `picturing-fb-dynamics` and `picturing-fb-reals`
carry the same version number, released together, even when only one
of them changes; matching numbers go together.

## Dependencies and their licenses

| Package | License |
|---|---|
| NumPy | BSD-3-Clause (bundled parts: 0BSD, MIT, Zlib, CC0-1.0) |
| SciPy | BSD-3-Clause |
| Matplotlib | Matplotlib License (PSF-based, BSD-compatible) |
| mpmath | BSD-3-Clause |
| pytest (tests only) | MIT |

All are permissive licenses compatible with the MIT License of this
code, as are the libraries they in turn depend on.  None of them is
included in this repository.

## License

The code is licensed under the MIT License; see `LICENSE`.

This repository ships no data files: the cached arrays above are
recomputed locally by the scripts.  Any data files distributed with a
release of this code are licensed under the Creative Commons
Attribution 4.0 International License (CC BY 4.0).

The paper itself is not part of this repository; it is available on
Zenodo under CC BY 4.0, a separate license from that of the code.

## Versions

- v1.0.0 (tag `v1.0.0`, archived on Zenodo as
  doi:10.5281/zenodo.24444648) goes with the version of the paper
  submitted to arXiv on November 22, 2026, arXiv:2612.11794v1.
- v1.1.0 goes with the revised version.  Changes: enclosures printed by
  `verify_growth.py` are rounded outward (the last digit of the lower
  endpoints drops by one); `K`, `K_w`, `K_w_mp` and `uv_from_w` return
  nan or None for orbits still undetermined after `maxit` steps; zero
  counts of f(t, 0) and g(t, 0) added to `claims.py`; one new test.
  The certified computation is now also the computational input to
  Theorem D (new in the revised version), and the remark on zeros of
  f(t, 0) is Remark 6.5 (was 6.4).  Equation numbers cited here are the
  same in both versions; Section 6.1 of the earlier version is now
  Section 6, and Section 6.5 is now Section 7.4.
- v1.2.0 goes with the version of November 29, 2026.  Changes to the
  figures only: the legends inside the axes of Figures 1 and 2 are
  removed (the captions explain the colours, dashes and dots), the
  curves for t < 0 in Figure 4 are dotted as well as brown, and the
  figure suffix is `_1129`.  Numbers of results are unchanged.
- v1.3.0 goes with the version of December 1, 2026, in which Theorem D
  is proved without computation, on the negative axis, through the new
  Lemma 6.3.  `verify_growth.py` is unchanged but is no longer an input
  to any proof; its docstring and this README say so.  The bottom
  heading of Figure 1 reads (y/2, x/2), matching the caption, and the
  figure suffix is `_1201`.  Theorem 6.3 is now Theorem 6.4, Lemma 6.4
  is Lemma 6.5, and Remark 6.5 is Remark 6.6.
- v1.4.0 goes with the version of December 6, 2026, which adds
  Corollaries 6.7 and 7.13 (parameter-free interdefinability) and
  Appendix A; none of these involves computation.  Changes to the code:
  `fnum.py` is now the module shared byte for byte with
  `picturing-fb-dynamics`, with a docstring that refers to no numbered
  result; the flow lines and the continuation of curves in S, used only
  by the dynamics paper, have moved to that repository, as have the two
  sheet caches of `common.py`; `claims.py` labels follow the current
  numbering (Sec. 5.3, Remark 6.5, Sec. 7.6); the figure suffix is
  `_1206`; and `.zenodo.json` no longer fixes a version number, so that
  Zenodo takes it from the release tag, and links the record to the
  paper's preprint record.  The regenerated figures are
  byte-identical to those of v1.3.0 apart from their names, and every
  number is unchanged.
- v1.5.0 goes with the version of December 9, 2026, in which
  Theorem C^d holds for every |c| > 1 and Theorem D^d for every real
  c > 1, through a rigidity theorem of Cantat and Dujardin; the new
  Appendix B proves both from a proposition of theirs with a short
  proof.  Lemma 7.12 (one-sided edges) replaces Proposition 7.12 of
  December 6 (the exceptional parameters); every other number in
  Section 7 is unchanged.  None of this involves computation by
  machine.  Figure 2 gains a lower row: the corner of S at its right
  end w_+ at the scales lambda_u^-7, lambda_u^-8 and lambda_u^-9,
  where lambda_u = (3 + sqrt 13)/4 is the unstable eigenvalue at the
  saddle point q, with the curves |u| = 4^k, the zeros of u, and ticks
  giving Re w and Im w.  The boundary of S repeats from each panel to
  the next, and the curves from the first to the third, with k larger
  by 1.  S is now filled in the light blue of Figure 3, with a dark
  blue boundary, and the level curves are coloured from purple to
  green, on one scale in the lower row.  Figure 4 fills the real basin
  light gray, as in the log-periodic paper.  As in that paper, the
  paper now writes (u, v) for linearized coordinates and (x, y) for
  coordinates in the basin, so Figure 1's axes read u and v; the
  docstring of `fnum.py`, shared with picturing-fb-dynamics, says so.
  The figure suffix is `_1209`; Figure 3 is byte-identical to that of
  v1.4.0 apart from its name, and every number is unchanged.  This
  README and the citation metadata also change, with the DOIs of the
  new versions of the two papers.

## Citation

Please cite the paper; see `CITATION.cff` (GitHub shows it under "Cite
this repository").  Releases are archived on Zenodo.

## Acknowledgement

This code was written and developed with Claude and ChatGPT.
