---
venue: ICRA
year: 2026
repo: AdrianPrados__GaussianPathwiseLfD
url: https://github.com/AdrianPrados/GaussianPathwiseLfD
commit: 54b814e
paper: Task Generalization with Pathwise Conditioning of Gaussian Process for Learning from Demonstration
languages: Python
ros: none
upstream_docker: none
replication_files: CLAUDE.md, Dockerfile, .dockerignore, docker/run_demo.py
base_image: python:3.10.18-slim-bookworm
gpu_required: "no"
data: bundled (RAIL, ADAM csv); downloaded LASA handwriting dataset at image build
demo: "four author scripts headless; the four comparison cases of the paper (own row); 400 random via-point sets without refitting"
run_command: "docker build -t pathwise-lfd:demo . && docker run --rm --init pathwise-lfd:demo"
result: partial
result_detail: "4/4 author scripts run; end points reached (D 0.000002-0.0007 mm, paper 0.0001-0.0002) and 400 random via sets met without refitting; path direction cosines not reproduced (start -0.97/1.00/0.83/0.59, end 0.99/0.92/1.00/0.97; paper 0.99-1.00); update 0.06-0.09 s on a loaded CPU (paper 0.025-0.028 s)"
fixes: "pinned Python 3.10 stack (TF 2.15.1, GPflow 2.9.2, NumPy 1.26.4), upstream lists no versions; undeclared autograd, pandas and pyLasaDataset added; link for the hard-coded /home/adrian data path; Agg backend"
image_size: 2.16 GB
build_minutes: 3
work_minutes: 20
date: "2026-12-27"
---

## Summary

The method fits one Gaussian process per dimension to a demonstration and then moves the learned trajectory to new
via-points with a linear (pathwise) correction, without refitting. The released code does this: new end points and
interior via-points are met to numerical precision. The table's direction cosines did not come out of the released
code: orientation is a separate output channel there and does not steer the path. The result is `partial`.

## Repository

Position scripts (`PathwiseGMP_2D/3D.py`), orientation scripts (`OrientationExample2D/3D.py`), the GP (`ProGP.py`) and
a copy of GPflowSampling. Interactive, camera, KUKA and ADAM scripts were not run. The repository has no script for the
paper's table, and no code for its baselines (TP-GPR, TP-GMM, TP-ProMP, Synthetic TP-GMM), which were left out.

## Steps

1. The paper is closed and no open copy was found. The numbers come from the table image on the authors' project page.
2. The pass criterion was written before the first run. The inputs of the four cases are **my reading** of the page's figures:
   new end points, and the axis of each U-shape (a few degrees of reading error). The LASA shape is the one that starts
   closest to the drawn demonstration: LShape, Khamesh, Snake, Saeghe (0.07-0.25 mm away). Case 3 has the shape and
   end points of `OrientationExample2D.py`.
3. First build stopped: `gpflow` needs the package `tensorflow`, so with `tensorflow-cpu` pip also fetched TF 2.22. Pinned `tensorflow==2.15.1`.
4. `docker/run_demo.py` (mine) calls the authors' `ProGpMp` and `updates.exact` with the settings of `OrientationExample2D.py`
   (one demonstration, every 40th point, noise 1.0, unit lengthscale). The metrics are mine, from the page's definitions.
5. Two full runs gave identical metrics (timings apart). After them I corrected one line of the demo: check D2 had
   printed PASS although no sample qualified; it now prints n/a. A third run with the final file gave the same metrics.

## Result

| Case | Start cos (paper) | End cos (paper) | D, mm (paper) | Update, s (paper) |
|---|---|---|---|---|
| 1 final near | -0.9657 (0.9899) | 0.9874 (0.9996) | 0.000002 (0.0002) | 0.064 (0.0261) |
| 2 final far | 1.0000 (0.9973) | 0.9213 (0.9997) | 0.000116 (0.0002) | 0.064 (0.0277) |
| 3 both near | 0.8340 (0.9999) | 0.9999 (0.9998) | 0.000042 (0.0002) | 0.062 (0.0249) |
| 4 both far | 0.5939 (0.9997) | 0.9732 (0.9999) | 0.000692 (0.0001) | 0.062 (0.0280) |

Times: median of 50 updates, run 1, two CPUs of a shared machine (load 3.6-6.3); 0.060-0.086 s over the three runs.

| Check (limit fixed beforehand) | Outcome |
|---|---|
| A: author scripts finish | pass, 4 of 4 |
| B1: D at most 0.001 mm | pass |
| B2: path cosines at least 0.98 | **fail**: only 3 of 8 values reach it, and no case has both |
| C: update at most 0.05 s | **fail** on this loaded CPU; not a fair speed comparison |
| D1: 4 x 100 random via sets, error at most 0.001 mm | pass, largest 1e-14 mm |
| D2: change at most 5 % beyond 3 s from every via | **not tested**: no sample was that far from every via-point |
| E: runs repeat | pass, difference 0 |

- **Orientation channel.** The cosine of the conditioned angle against the wanted one is 1.0000 in all cases. This holds by
  construction, and it is not the metric the page defines (the direction of the trajectory).
- **Chord length (added after the runs).** The page does not say over what length the direction is taken. The first grid step
  is very short (0.006-0.08 mm), which explains the -0.97 of case 1: over 0.5-5 mm it is 0.98-1.00. No length from
  0.5 to 5 mm brings all cases to 0.98: case 4 stays at 0.64-0.86 at the start and case 2 at 0.93-0.96 at the end.
- **Shape (added after the runs).** With end-point changes only, the path 1 s or more from both ends still moves by up to 55-60 % of the
  largest shift, and by up to 1.1 % beyond 3 s (case 3, the only one long enough). Three of the four demonstrations last about 3 s,
  so "keeps the demonstrated shape" holds only far from the changed points.
- **Refitting** one primitive took 3-55 s, against less than 0.1 s for the update.

## How to reproduce

```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/AdrianPrados__GaussianPathwiseLfD.git
cd AdrianPrados__GaussianPathwiseLfD
docker build -t pathwise-lfd:demo .
mkdir -p out && docker run --rm --init --user "$(id -u):$(id -g)" -e OUT_DIR=/out -v "$PWD/out:/out" pathwise-lfd:demo
```

It takes about 3 minutes and ends with `[demo] RESULT: PARTIAL` (exit code 0). `out/` holds `metrics.json` and the trajectories.

## Limitations / notes

- The cosine mismatch may come from a step that is not in the repository. The figure of case 2 shows a kink just before the
  goal, which would fit extra via-points near the ends; this is a guess and was not tested.
- The timer in `OrientationExample2D.py` starts after the update is computed, so the 0.0007 s it prints is not the update time.
  The timers of the two `PathwiseGMP` scripts do cover it (0.05-0.06 s here, first call).
- The real robot, simulator and camera experiments were not attempted.
- Review (main session): cosines and D recomputed from the saved trajectories: same values. The pathwise update written again from its formula in plain NumPy (new end times on the grid) follows the saved paths within 0.035 mm. That the timer of `OrientationExample2D.py` starts after the update is confirmed in the source.
