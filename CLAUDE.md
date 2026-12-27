# CLAUDE.md

Movement primitives from one demonstration: a Gaussian process per dimension (`ProGP.py`, autograd + SciPy
trust-constr) gives a prior trajectory; pathwise conditioning (`gpflow_sampling`, a copy of GPflowSampling)
moves it to new via-points with `updates.exact`, without refitting (ICRA 2026).

## Architecture
- `ProGP.py`: `ProGpMp(X, Y, via_t, vias, dim, demos, size, observation_noise)`, then `BlendedGpMp`, `predict_BlendedPos`.
- `PathwiseGMP_2D.py` (LASA), `PathwiseGMP_3D.py` (RAIL): fit, adapt, plot.
- `OrientationExample2D.py` / `3D.py`: orientation as extra independent dimensions. It does not steer the path tangent.
- `Interactive*`, `kuka*`, `ADAM*`, `Aruco*`: need a display, a camera or the ADAM simulator/robot; not covered in Docker.
- The 3D scripts read `/home/adrian/.../FlowGMP`; the image provides it as a link to `/app`.

## Docker (added by the replication)
- `docker build -t pathwise-lfd:demo . && docker run --rm --init pathwise-lfd:demo` (CPU, about 3 min).
- `docker/run_demo.py`: four author scripts, the four comparison cases of the paper, random via-points.
  End points and directions were read from the project page's figures. `OUT_DIR` keeps metrics and trajectories.
- Exit code 0 also for `PARTIAL`: the path-direction and time checks do not reach the paper's values.
