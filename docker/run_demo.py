"""Headless demo: the authors' scripts, then the metrics of the paper's table.

1. runs four of the authors' example scripts unmodified, each in its own process;
2. learns the GP movement primitive once per LASA demonstration and adapts it to
   the new end points of the four comparison cases (values read from the figures
   of the project page), with the same calls as OrientationExample2D.py;
3. adapts each primitive to random via-points, without any retraining.

Environment: OUT_DIR (default: a temporary directory), N_RANDOM (default 100).
"""
import contextlib
import io
import json
import os
import subprocess
import sys
import tempfile
import time

os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pyLasaDataset as lasa  # noqa: E402
import tensorflow as tf  # noqa: E402
from gpflow import kernels  # noqa: E402
from gpflow.config import default_float  # noqa: E402

from gpflow_sampling.sampling import updates  # noqa: E402
from ProGP import ProGpMp  # noqa: E402

SCRIPTS = ("PathwiseGMP_2D.py", "PathwiseGMP_3D.py",
           "OrientationExample2D.py", "OrientationExample3D.py")
GAP = 40
# demo start used to identify the LASA shape, new start, new end, directions (deg)
CASES = (
    ("final near", (-30.0, 43.3), None, (6.0, 7.0), -64.5, -8.7),
    ("final far", (-43.0, -22.0), None, (15.0, -20.0), -82.8, 46.5),
    ("both near", (36.0, 24.0), (25.0, 27.0), (4.0, -2.0), -155.7, -133.8),
    ("both far", (33.0, 42.0), (40.0, 31.0), (-10.0, 17.5), -171.0, -123.7),
)
PAPER = ((0.9899, 0.9996, 0.0002, 0.0261), (0.9973, 0.9997, 0.0002, 0.0277),
         (0.9999, 0.9998, 0.0002, 0.0249), (0.9997, 0.9999, 0.0001, 0.0280))


def run_scripts(out_dir):
    """Run the authors' scripts; return True when all of them finish."""
    all_ok = True
    for name in SCRIPTS:
        start = time.time()
        with open(os.path.join(out_dir, name + ".log"), "w", encoding="utf-8") as log:
            code = subprocess.run([sys.executable, name], stdout=log,
                                  stderr=subprocess.STDOUT, check=False,
                                  timeout=900).returncode
        print(f"[demo] {name}: exit {code}, {time.time() - start:.0f} s", flush=True)
        all_ok = all_ok and code == 0
    return all_ok


def find_shape(start):
    """Name of the LASA shape whose first demonstration starts closest to start."""
    best = None
    files = sorted(os.listdir(os.environ["PYLASADATASET_DATA_DIR"]))
    for name in [f[:-4] for f in files if f.endswith(".mat")]:
        first = getattr(lasa.DataSet, name).demos[0].pos[:, 0]
        dist = float(np.linalg.norm(first - np.asarray(start)))
        if best is None or dist < best[1]:
            best = (name, dist)
    return best


def learn(shape):
    """Fit the movement primitive to one demonstration (as OrientationExample2D)."""
    np.random.seed(30)
    data = getattr(lasa.DataSet, shape)
    pos, times = data.demos[0].pos[:, ::GAP].T, data.demos[0].t[:, ::GAP].T
    start = time.time()
    with contextlib.redirect_stdout(io.StringIO()):
        model = ProGpMp(times, pos, times[[0, -1]], pos[[0, -1]], dim=2, demos=1,
                        size=len(pos), observation_noise=1.0)
        model.BlendedGpMp(model.ProGP)
        grid = np.arange(0.0, times[-1, 0], data.dt)
        mean = np.vstack(model.predict_BlendedPos(grid.reshape(-1, 1))[0]).T
    plt.close("all")
    return grid, float(times[-1, 0]), mean, time.time() - start


def adapt(grid, prior, via_t, via_y):
    """Pathwise update of prior (N, D) towards via_y at via_t; no retraining."""
    start = time.perf_counter()
    kernel = kernels.SeparateIndependent(
        [kernels.SquaredExponential(lengthscales=1.0) for _ in range(prior.shape[1])])
    index = [int(np.argmin(np.abs(grid - t))) for t in via_t]

    def tensor(array):
        return tf.convert_to_tensor(array, dtype=default_float())

    delta = updates.exact(kernel, tensor(np.reshape(via_t, (-1, 1))),
                          tensor(via_y[None]), tensor(prior[index][None]), diag=0.0)
    new = (tensor(prior[None]) + delta(tensor(grid.reshape(-1, 1)))).numpy()[0]
    return new, time.perf_counter() - start


def direction_cosine(vector, degrees):
    """Cosine between a 2D vector and a direction in degrees."""
    angle = np.deg2rad(degrees)
    return float(vector @ [np.cos(angle), np.sin(angle)] / np.linalg.norm(vector))


def table_case(case, learned, out_dir, number):
    """Metrics of one comparison case."""
    _, _, new_start, new_end, dir_start, dir_end = case
    grid, t_end, prior, fit_time = learned
    ends = np.array([prior[0] if new_start is None else new_start, new_end])
    step = np.diff(prior, axis=0)
    theta = np.unwrap(np.arctan2(step[:, 1], step[:, 0]))
    prior3 = np.column_stack((prior, np.append(theta, theta[-1])))
    want = np.deg2rad([dir_start, dir_end])
    near = prior3[[0, -1], 2]
    want = near + (want - near + np.pi) % (2 * np.pi) - np.pi
    runs = [adapt(grid, prior3, [0.0, t_end], np.column_stack((ends, want)))
            for _ in range(51)]
    new = runs[-1][0]
    np.savetxt(os.path.join(out_dir, f"case{number}.csv"),
               np.column_stack((grid, prior3, new)), delimiter=",", comments="",
               header="t,prior_x,prior_y,prior_theta,new_x,new_y,new_theta")
    return {
        "start_cos": direction_cosine(new[1, :2] - new[0, :2], dir_start),
        "end_cos": direction_cosine(new[-1, :2] - new[-2, :2], dir_end),
        "start_cos_theta": float(np.cos(new[0, 2] - want[0])),
        "end_cos_theta": float(np.cos(new[-1, 2] - want[1])),
        "distance_mm": float(np.linalg.norm(new[0, :2] - ends[0])
                             + np.linalg.norm(new[-1, :2] - ends[1])),
        "update_s_median": float(np.median([r[1] for r in runs[1:]])),
        "update_s_first": runs[0][1],
        "fit_s": fit_time,
    }


def random_vias(learned, rng, count):
    """Largest via error and largest relative change far from every via."""
    grid, _, prior, _ = learned
    size = len(grid)
    errors, far = [], []
    for _ in range(count):
        index = np.array([0, rng.integers(int(0.2 * size), int(0.8 * size)), size - 1])
        shift = rng.uniform(-10, 10, (3, 2))
        new, _ = adapt(grid, prior, grid[index], prior[index] + shift)
        errors.append(np.linalg.norm(new[index] - prior[index] - shift, axis=1).max())
        away = np.abs(grid[:, None] - grid[index]).min(axis=1) > 3.0
        if away.any():
            change = np.linalg.norm(new - prior, axis=1)[away].max()
            far.append(change / np.linalg.norm(shift, axis=1).max())
    return {"max_via_error_mm": float(max(errors)), "sets_with_far_samples": len(far),
            "max_far_change": float(max(far)) if far else None}


def main():
    """Run everything, print the table and the result line."""
    out_dir = os.environ.get("OUT_DIR") or tempfile.mkdtemp(prefix="pathwise_")
    count = int(os.environ.get("N_RANDOM", "100"))
    checks = {"A scripts": run_scripts(out_dir)}
    rng = np.random.default_rng(0)
    results = []
    for number, (case, paper) in enumerate(zip(CASES, PAPER), 1):
        shape, offset = find_shape(case[1])
        learned = learn(shape)
        row = {"case": case[0], "shape": shape, "shape_start_offset_mm": offset,
               "duration_s": learned[1]}
        row.update(table_case(case, learned, out_dir, number))
        row.update(random_vias(learned, rng, count))
        results.append(row)
        print(f"[demo] case {number} {case[0]} ({shape}, start offset {offset:.2f} mm, "
              f"{learned[1]:.2f} s): start cos {row['start_cos']:.4f} (paper {paper[0]}), "
              f"end cos {row['end_cos']:.4f} ({paper[1]}), D {row['distance_mm']:.6f} "
              f"({paper[2]}), time {row['update_s_median']:.4f} s ({paper[3]}); "
              f"theta channel {row['start_cos_theta']:.4f}/{row['end_cos_theta']:.4f}; "
              f"fit {row['fit_s']:.1f} s", flush=True)
        print(f"[demo]   random vias: max error {row['max_via_error_mm']:.2e} mm, far "
              f"change {row['max_far_change']} in {row['sets_with_far_samples']} sets",
              flush=True)
    checks["B1 distance"] = all(r["distance_mm"] <= 1e-3 for r in results)
    checks["B2 path cosines"] = all(min(r["start_cos"], r["end_cos"]) >= 0.98
                                    for r in results)
    checks["C time"] = all(r["update_s_median"] <= 0.05 for r in results)
    checks["D1 via error"] = all(r["max_via_error_mm"] <= 1e-3 for r in results)
    far = [r["max_far_change"] for r in results if r["max_far_change"] is not None]
    # None: no sample is farther than 3 s from every via-point, so nothing is tested
    checks["D2 shape kept"] = max(far) <= 0.05 if far else None
    with open(os.path.join(out_dir, "metrics.json"), "w", encoding="utf-8") as file:
        json.dump({"checks": checks, "cases": results}, file, indent=1)
    for name, passed in checks.items():
        print(f"[demo] {name}: {'n/a' if passed is None else 'PASS' if passed else 'FAIL'}")
    core = checks["A scripts"] and checks["D1 via error"] and checks["D2 shape kept"] is not False
    verdict = "PASS" if all(v is not False for v in checks.values()) else "PARTIAL" if core else "FAIL"
    print(f"[demo] RESULT: {verdict}")
    return 0 if core else 1


if __name__ == "__main__":
    sys.exit(main())
