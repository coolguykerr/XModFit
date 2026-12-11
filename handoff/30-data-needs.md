# Data needs: measurements that tests in this repository are waiting for

One list of the experiments, beamtime requests and data requests that our checks need but
that no data we hold can answer. Started 2026-12-04, for the reflectivity error audit
(docs 23, 26, 29; doc 29 is on branch `claude/counting-excess-source`, not yet merged into develop). Add any other area's needs here too, so that a beamtime plan can be
built from one table.

**How to use this file.**
- **Adding a row:** say what the measurement is, which open question it settles, and the
  document that records the question. Do not restate the analysis; point to it.
- **When data arrive:** record the result in the source document, then mark the row
  answered here, with the date and where the result is.
- **Data policy:** private data stay out of the repository; only derived numbers go in the
  documents.

**Relation to LSS_Reader2's `docs/DATA_NEEDS.md`.** That file is the reader owner's list,
and this repository does not edit it. Where a row below is the same request as one of
theirs, the "theirs" column gives its number. Their row 34 (back-to-back repeats) and row 33
(the PILATUS3 dispersion test) are already filed there.

**Our addendum there.** These rows are also in LSS_Reader2 as
[`docs/DATA_NEEDS_ADDENDUM_XMODJOINTFIT.md`](https://github.com/Dave-J-W/LSS_Reader2/blob/main/docs/DATA_NEEDS_ADDENDUM_XMODJOINTFIT.md)
(pushed 2026-12-04, `32c63e16`): a file of our own beside theirs, numbered A1–A11 (E1–E11
here, in the same order; A10 holds only E10's Anorad flag), with a self-contained summary of what is known. We write and edit
it there, and touch no other file in that repository. When a row changes here, change it there too.

## Status key

- **open:** no data yet.
- **partial:** some data exist but cannot settle it.
- **answered:** done; the source document holds the result.
- **no beamtime:** settled from data already taken, by whoever holds them.

## 1. The reflectivity error excess (doc 29)

**Background.** LSS_Reader2 scales the counting error by a constant 1.12 by default
(`lss_core/errors.py`, since 2026-11-28). On the NX DPPC scans the excess over counting
does not behave like a constant scale. It rises with brightness: s 1.84 above 10⁵ counts
per point, against 1.16 below. A fixed fraction of R per point, X ≈ 0.3 %, describes that
pattern. Neither shape is adopted (user, 2026-12-04: understand the source first).

**Settled from the data we have** (doc 29 §4–§5):
- **Ruled out:** detector pixels, flat field, box size, background boxes, wild points,
  spot motion and angle jitter, and the curve's own shape at the bright points.
- **Minor:** the monitor.
- **Disfavoured but not excluded:** fluctuations that a longer count averages out.

**What the rows below must decide:**
- whether the excess comes from moving the spectrometer between points;
- how much of the error is shared by neighbouring points;
- whether fluctuations on a 2–10 s timescale contribute;
- whether brightness or position in the scan is what predicts the excess.

| # | measurement | data wanted | settles | returned as | source | theirs | status |
|---|---|---|---|---|---|---|---|
| E1 | **Still against moved frames** | 20–40 frames at one specular Qz, 10⁵–10⁶ counts per frame, 2 s, taken twice: once still (as 20251211 S13), once with the spectrometer driven away and back to the same Qz before every frame (the motors an `hklscan` moves). Motor readbacks per frame where SPEC allows. At two Qz, one near 0.05 and one near 0.15 Å⁻¹ (footprint dependence) | Whether X comes from moving between points: the still series measures the frame-level part, the moved series adds the positioning; with u²N ≫ 1, s₆² − 1 = u²N gives u directly. Readbacks can pin a difference to one motor | s₆ and u for each series, still and moved; per-frame readbacks against ln R | doc 29 §6 item 1 | — | open |
| E2 | **Back-to-back repeat scans** | In a few runs, one scan of a series repeated at once on the same Qz grid, absorber and counting time; a few pairs across the Qz range, including high counts through a minimum | The part of the excess that neighbouring points share (a drift within a scan; S13 shows a ≈ 0.5 % drift at a fixed position, τ ≳ 80 s). Whether the large bright windows repeat at the same Qz (an angle-tied effect) or not (noise). The repeat cancels the curve exactly, which no within-scan test can do | Per pair, the point-by-point difference of ln R with counting errors, and each point's time | doc 29 §6 item 2; doc 23 §4.1 (#380, C107) | 34 | open |
| E3 | **One Qz range at two counting times, alternating** | One scan's Qz range measured at 2 s and at 5–10 s, at the same absorber, in alternating order (2, 5, 2, 5 s …). Or a scan whose counting time changes partway at constant absorber | Whether a longer count averages the excess out: a fluctuation faster than the count predicts X ∝ 1/√T (X at 5.5 s ≈ 0.6 × X at 2 s). The existing scans fix T per scan, so T is confounded with scan, Qz and absorber | X (and s) per counting time at matched counts, each with its own Poisson replay | doc 29 §4.6 | — | open; partial from the NX scans (§4.6: 0.35 % at 2 s, 0.30 % [0, 0.38] at 5–7 s, 9 windows); LSS_Reader2 #457 has counting time among its predictors |
| E4 | **Short-frame still series at a bright point** | A fixed-position series of 1–2 s frames (50 or more) at a bright specular Qz near 0.05–0.10 Å⁻¹, 10⁵ counts per frame or more; with the frames summable to 10, 20, 40 s | Sample or beam fluctuations with 2 s ≲ τ ≲ 10 s, which a 2 s scan point sees but the existing 10 s frames average out. The frame-sum test (Allan type) then covers 2 to 80 s | u(T) against summed frame length, with the log-log slope; also on the curve-free pixel-set ratios | doc 29 §4.6 | — | **answered 2026-12-05** (LSS_Reader2 #456, C113): a 2–10 s part ≤ 0.029 % at 2 s; at a fixed position the excess is mostly fast (sub-second), 0.106 % at 2 s in the one bright beamtime |
| E5 | **A scan in reverse Qz order** | One reflectivity series (or one absorber's scan) measured from high to low Qz, beside the usual order on the same sample | Whether the excess follows brightness or position in the scan: the bright points always come first, just after an absorber change, so the two cannot be told apart now | s and X by counts and by position in the scan, for each order | doc 29 §4.1, §4.6 | — | open |
| E6 | **Bare water and a second film, same layout** | Reflectivity of bare water and of a film other than DPPC, with the NX scan layout and counting times | Whether X follows the sample (surface motion) or the instrument | s and X per run, in the same bins as doc 29 §4.1 | doc 29 §6 item 4 | — | open |
| E7 | **Refit of the private runs** | No new data: the owner's private runs, refitted per run with LSS_Reader2's `estimate_scale` | Whether a constant scale (C63: s 1.05–1.14 in every counts bin, X 0.10 %) or a per-point term (NX: X 0.31 %, s near 1) describes the data in general | s, X and their Δln L per run; whether each run's brightest windows sit near minima (curve-shape leakage, doc 29 §4.5) | doc 29 §6 item 3 | — | **answered 2026-12-04** (LSS_Reader2 #457, C112): not flat run by run; both a scale (about 1.07 over replay) and X (0–0.31 % by run, median 0.13 %), carried by scan and beamtime. **Adopted 2026-12-08** as LSS_Reader2's default (the owner, #457, 9df4d333): × 1.08 plus X = 0.135 %, the median of 17 beamtimes; #457 reopened for the source |
| E8 | **PILATUS3 dispersion test** | About 50 repeated frames of a steady beam with pixels at 10³–10⁵ counts, the 200K at 4.5 keV | Variance against mean per pixel, and for the box sum, which the 1.12 is applied to (doc 23 §4.1: our suggestion to add the box sum and the neighbour covariance was not taken up) | Variance / mean per pixel and per box against counts | doc 23 §4.1 (#380) | 33 | open (filed there per pixel only) |
| E9 | **The excess by run cycle, and across the December 2025 upgrade** | No new data: the private runs and series of C112 / C113, each beamtime labelled with its run cycle (YYYY-N), a sub-label where the settings changed within a cycle, and its X-ray energy (allowed by the owner 2026-12-07) | Whether the spread of X between beamtimes is carried by the run cycle (the instrument's settings), by the upgrade, or by neither; and so which cycles the 1.12 default holds for | Per-beamtime s, X, s over replay by counts and the calibrated scale, grouped by cycle; Δln L for an X per cycle against one X and one per beamtime | doc 23 §4.1 (#504) | A9 (addendum) | **partly answered 2026-12-07** (LSS_Reader2 #504, first findings): all 18 private beamtimes are after the upgrade (earliest 2025-12), in cycles 2025-3 (1), 2026-1 (3), 2026-2 (5), 2026-3a (8) and 2026-3b (1: B079d, C113's quiet reference, with its own energy, detector arm and monitor gain). **The upgrade split cannot be made from any data on hand**: the NX runs are after it too, and it would need reflectivity from before December 2025. **Answered 2026-12-08** (C130, 31e138b2): X by cycle 0.312 / 0.184 / 0.082 / 0.070 %, but a cycle's beamtimes differ (Δln L 51.0 for 13 more) and the cycles beat shuffled labels only at p 0.02–0.03, with no drift in time: **X is per beamtime, not per cycle.** The calibrated scale is 1.082 pooled, 0.95–1.10 by cycle. **Upgrade answered 2026-12-10** (#457, the archive's 72 older 10 keV runs): X at 10⁵–10⁶ counts 0.182 % before against 0.131 % after, unchanged at 10⁴–10⁵. A drop at the bright points only fits a source in the beam. Asked: the per-beamtime spread before and after |
| E10 | **The excess against setup and sample position** | No new data: the private runs' SPEC headers (Sample_H, Sample_X, slits per scan; the height-alignment scans), labelled by setup | Whether extraneous scatter or the illuminated geometry (footprint, liquid level, meniscus), which depend on the configuration, carry X or the faint scale | Within one setup and beamtime, X and the faint s per scan against height, time and change since alignment, slits, Sample_X, the footprint plateau; X and s by setup | doc 23 §4.1 (#507) | A10 (addendum; the Anorad flag only) | **answered 2026-12-08** (LSS_Reader2 #507, C131): X tracks none of them (0 of 20 held tests at p < 0.05); the height and footprint route is set aside for X. One lead for the faint scale: lower in the two minority setups (lens motors listed, or an_Sam_H), p 0.021 pooled, 0.100 within cycles. The trough or cell type is not in the headers. More an_Sam_H beamtimes beside Sample_H ones in one cycle would decide it. **Anorad flag answered 2026-12-09** (#457): yes in 2 of 18 beamtimes, exactly U3, so U3 is the Anorad setup; the steering mirror is not recorded. **The archive (2026-12-10)** adds one Anorad beamtime, B7177 (2021-3), which is ordinary at 10³–10⁴ (1.07): the lead is p 0.094 like for like, and belongs to the two 2026 beamtimes. Asked: whether the HHRM and crystal motors are listed and moving, to separate the stage from the mirror |
| E11 | **Harmonic content in the beam** | No new data for the first tests: the private runs and joins, with absorber units, energy and the `anorad` flag (E10). For a future beamtime: counts with the PILATUS threshold set above the fundamental, through the usual foil sets, once per beamtime | Whether a fluctuating harmonic share carries part of X: the foils amplify it at the bright points, the detector and monitor weigh it differently, and the Anorad setup steers the beam with a harmonic-rejection mirror | X against absorber units at matched counts; the overlap-step scatter against absorber difference; X by energy and `anorad`; the implied harmonic share per beamtime | doc 23 §4.1 (#536) | A11 (addendum) | open (filed 2026-12-08); **parked by the owner 2026-12-09**, no tests run. Against: C113's fixed-position excess is from B079d at 30 keV. For: the join step rises +0.24 % ± 0.09 % per absorber unit |

**Most informative first:** E1 and E2, which together bear on every candidate left. They
also cost little beam: about 80 frames, plus a repeated scan. E3–E5 fit into the same
beamtime. E7 needs no beamtime.
