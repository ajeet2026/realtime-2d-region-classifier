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
region-engine --serve             # web viewer: open http://localhost:8000
region-engine --live              # animated desktop window (needs matplotlib)
region-engine -c configs/polygons.toml --noise 0.02 --save-plot run.png
```

### Web viewer (localhost)

```bash
region-engine --serve                 # then open http://localhost:8000
region-engine --serve --port 9000     # another port
```

The page shows the map, a big In A / In B / Outside label and the live distance signals.
It needs no extra packages. The Python engine runs the simulation and streams each
reading to the browser. You can add `?seed=5&noise=0.02&speed=2` to the URL
(`speed` is a time multiplier). The *Restart* button runs it again.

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

**Extra rules (recovering from mistakes).**
- **Size check (self-correction).** A point inside a region can never be farther from
  its boundary than the region's "largest inside distance" (for a circle, its radius).
  If the engine says "In A" but `get_dist_a()` is bigger than that, it must be wrong and
  is forced back to Outside. So one wrong flip no longer stays wrong for the rest of the run.
  Turn off with `self_correct = false`.
- **Automatic start.** With `initial_region = "auto"` (default) the answer is `Unknown`
  until the size check proves where the sensor is, which is usually the first reading
  if the sensor starts away from the regions. You can still set `outside`, `a` or `b`.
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
| `[classifier]` | `initial_region` (`auto` / `outside` / `a` / `b`), `self_correct`, `max_speed`, `noise_tolerance`, `margin` |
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
  viz.py         desktop animation and saved plots (optional, matplotlib)
  web.py         localhost web viewer (standard library only)
  cli.py         command line
```

## How well does it work?

30 random runs per row, default scenario, 120 s each. "Without fix" means
`self_correct = false` and a known start.

| Sensor noise | Without fix: worst run | With fix: worst run | With fix: median |
|---|---|---|---|
| 0.00 | 99.4% | 99.4% | 99.6% |
| 0.02 | 14.7% | **92.1%** | 98.8% |
| 0.05 | 8.3% | **89.5%** | 97.1% |
| 0.10 | 4.9% | **82.3%** | 89.2% |
| 0.20 | 16.3% | 70.9% | 80.6% |

Without the fix, one wrong flip could ruin a whole run. With it, the engine recovers.

## Limitations (please read)

- **Unknown start.** In `auto` mode the answer is `Unknown` until the sensor has been far
  enough from a region to prove it is outside. If it starts right next to a region, that
  can take a while.
- **The size check only helps once the sensor moves away.** After a wrong flip, the answer
  stays wrong while the distance is still below the region's limit. Small regions recover
  fastest.
- **Grazing.** A path that comes within the threshold of a boundary and turns back looks
  like a crossing until the size check fixes it. Keep `max_speed * dt` small compared with
  the region size and the gaps.
- **Fast motion or slow sampling** (`max_speed * dt` close to the gap between regions)
  makes crossings ambiguous.
- **Heavy noise** (above about 0.1 in the default scenario) still gives many wrong ticks,
  even though the engine recovers. Raise `noise_tolerance` or lower the noise.
- A crossing in the very last reading is not yet confirmed (the ~1 tick delay).

## License

MIT
