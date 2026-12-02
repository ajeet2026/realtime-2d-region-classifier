# region-engine

Real-time 2D region classification. A simulated GPS sensor moves through two disjoint
regions, **A** and **B**. The classifier only sees two numbers per reading, the shortest
distance to each region's boundary, and reports **In A**, **In B** or **Outside** on every
reading, with no post-processing.

![example run](docs/example-run.png)

*Path coloured by the classifier's answer (top) and the two raw distance signals (bottom).*

## Quick start

Needs Python 3.11+. The engine has no dependencies. Plotting needs matplotlib.

```bash
git clone <your-repo-url> && cd region-engine
pip install -e ".[viz]"

region-engine                     # console run with the default scenario
region-engine --realtime          # same, but paced in real time
region-engine --live              # animated window (map, status, distance signals)
region-engine -c configs/polygons.toml --noise 0.02 --save-plot run.png
```

Example console output:

```
t=   5.15s  Outside -> In A    at (-6.11,  1.95)
t=   7.30s     In A -> Outside at (-6.02, -2.04)
...
accuracy: 99.63%   longest wrong stretch: 0.05s
region changes: true 8, detected 8
```

## The problem and the idea

`get_dist_a()` and `get_dist_b()` return an **unsigned** distance. A point 1 m inside a
region and a point 1 m outside it give the same number, so one reading cannot tell inside from outside.

The classifier uses how the distance **changes over time**:

1. A boundary is crossed when the distance falls to a low point and then rises again (a "V").
2. For each region, a small filter (`CrossingDetector`) finds the bottom of each V.
3. If the bottom is below a threshold, the sensor really crossed, so that region's
   inside/outside flag flips.

**Threshold.** If the sensor crosses a boundary between readings *k-1* and *k*, then
`d[k-1] + d[k] <= max_speed * dt`. So the lower reading is at most half a step:
`threshold = 0.5 * max_speed * dt * margin (+ noise tolerance)`.

**Extra rules.**
- The regions are disjoint, so "inside both" is impossible. If it happens, the weaker
  (less certain) entry is undone.
- Only past and current readings are used. The V is confirmed one reading after the
  crossing, so the answer is about 1 tick (0.05 s by default) late. Expect up to a few
  ticks with noise.

## Configuration

Everything is in a TOML file, and nothing is hard-coded in the engine. Unknown keys and
bad values give a clear error. See [`configs/default.toml`](configs/default.toml) and
[`configs/polygons.toml`](configs/polygons.toml).

| Section | Keys |
|---|---|
| `[regions.a]`, `[regions.b]` | `type = "circle"` (`center`, `radius`), `"rectangle"` (`center`, `width`, `height`, `rotation_deg`), or `"polygon"` (`vertices`, can be concave) |
| `[motion]` | `path`, `center`, `amplitude`, `frequency`, `phase_deg`, `start_param`, `mean_speed`, `speed_sigma`, `reversion_rate`, `min_speed`, `max_speed` |
| `[sensor]` | `noise_std` (Gaussian noise on distances) |
| `[classifier]` | `initial_region`, `max_speed`, `noise_tolerance`, `margin` |
| `[simulation]` | `dt`, `duration`, `seed`, `time_scale` |

CLI flags `--seed --duration --dt --noise --time-scale` override the file.

**Realistic motion.** Speed is not constant. It is a mean-reverting random process
(Ornstein-Uhlenbeck): it wanders around `mean_speed`, is pulled back to it, and is
clipped to `[min_speed, max_speed]`. The path is a parametric Lissajous curve (an ellipse
by default). The sensor moves along it by arc length, so the speed is in real units.

## Use as a library

```python
from region_engine import RegionClassifier

clf = RegionClassifier(get_dist_a, get_dist_b,      # your two zero-argument functions
                       max_step=max_speed * dt)
while True:
    print(clf.update())                             # Region.IN_A / IN_B / OUTSIDE
```

To add a new path type, add a class with `position(u)` and `speed_per_param(u)` to
`sensor.PATHS`.

## Development

```bash
pip install -e ".[dev]"
ruff check .
pytest
```

CI (GitHub Actions) runs lint and tests on Python 3.11 to 3.13.

```
src/region_engine/
  geometry.py    shapes: distance to boundary, inside test, overlap check
  config.py      TOML loading and validation
  sensor.py      simulated sensor: path, varying speed, get_dist_a/b
  classifier.py  CrossingDetector + RegionClassifier (the algorithm)
  simulation.py  ties sensor + classifier + hidden ground truth together
  viz.py         live animation and saved plots (optional)
  cli.py         command line
```

## Limitations (please read)

- **The start state must be known** (`initial_region`, default `outside`). Unsigned
  distances alone cannot reveal it.
- **Grazing.** A path that comes within the threshold of a boundary and turns back without
  crossing looks like a crossing. Keep `max_speed * dt` small compared with the region size
  and with how close the path can get to a boundary without crossing.
- **Fast motion or slow sampling** (`max_speed * dt` close to the gap between regions)
  makes crossings ambiguous.
- Very large noise (more than about a third of the threshold) needs a larger
  `noise_tolerance`, which adds delay.
- A crossing in the very last reading is not yet confirmed (the ~1 tick delay).

## License

MIT
