"""Optional plotting (matplotlib). Live animation and a saved picture of a finished run."""
from __future__ import annotations

from collections import deque

from .config import AppConfig
from .models import Region
from .simulation import Simulation, Tick

COLORS = {Region.OUTSIDE: "#888888", Region.IN_A: "#1f77b4", Region.IN_B: "#ff7f0e",
          Region.UNKNOWN: "#cccccc"}


def _mpl():
    try:
        import matplotlib.pyplot as plt
    except ImportError as exc:  # pragma: no cover
        raise ImportError("matplotlib is required for plotting.") from exc
    return plt


def _draw_regions(ax, cfg: AppConfig) -> None:
    for shape, color, name in zip(cfg.shapes(), (COLORS[Region.IN_A], COLORS[Region.IN_B]), "AB"):
        xs, ys = zip(*shape.outline())
        ax.fill(xs, ys, color=color, alpha=0.25)
        ax.plot(list(xs) + [xs[0]], list(ys) + [ys[0]], color=color, lw=1.5)
        ax.text(sum(xs) / len(xs), sum(ys) / len(ys), name, ha="center", va="center",
                fontsize=16, color=color, weight="bold")


def _limits(ax, cfg: AppConfig, extra=()) -> None:
    pts = [p for s in cfg.shapes() for p in s.outline()] + list(extra)
    xs, ys = zip(*pts)
    pad = 1.5
    ax.set_xlim(min(xs) - pad, max(xs) + pad)
    ax.set_ylim(min(ys) - pad, max(ys) + pad)
    ax.set_aspect("equal")


def save_plot(cfg: AppConfig, ticks: list[Tick], path: str) -> None:
    import matplotlib
    matplotlib.use("Agg")
    plt = _mpl()
    fig, (ax, ad) = plt.subplots(2, 1, figsize=(9, 9), gridspec_kw={"height_ratios": [3, 1]})
    _draw_regions(ax, cfg)
    ax.plot([t.x for t in ticks], [t.y for t in ticks], color="#bbbbbb", lw=0.8, zorder=1)
    for region in Region:
        pts = [(t.x, t.y) for t in ticks if t.estimate is region]
        if pts:
            ax.scatter(*zip(*pts), s=6, color=COLORS[region], label=region.value, zorder=2)
    _limits(ax, cfg, [(t.x, t.y) for t in ticks])
    ax.legend(loc="upper right")
    ax.set_title("Sensor path coloured by the classifier's answer")
    times = [t.t for t in ticks]
    ad.plot(times, [t.dist_a for t in ticks], label="get_dist_a()", color=COLORS[Region.IN_A])
    ad.plot(times, [t.dist_b for t in ticks], label="get_dist_b()", color=COLORS[Region.IN_B])
    ad.set_xlabel("time (s)")
    ad.set_ylabel("distance")
    ad.legend(loc="upper right")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def run_live(cfg: AppConfig, fps: int = 30, trail: int = 400, window_s: float = 20.0) -> None:
    plt = _mpl()
    from matplotlib.animation import FuncAnimation

    sim = Simulation(cfg)
    it = sim.ticks()
    per_frame = max(1, round(cfg.simulation.time_scale / fps / cfg.simulation.dt))
    xs, ys = deque(maxlen=trail), deque(maxlen=trail)
    ts, das, dbs = deque(), deque(), deque()

    fig, (ax, ad) = plt.subplots(2, 1, figsize=(8, 9), gridspec_kw={"height_ratios": [3, 1]})
    _draw_regions(ax, cfg)
    _limits(ax, cfg, [sim.sensor.position])
    (trail_line,) = ax.plot([], [], color="#bbbbbb", lw=1)
    (dot,) = ax.plot([], [], "o", ms=12, color=COLORS[Region.OUTSIDE])
    status = ax.text(0.02, 0.96, "", transform=ax.transAxes, fontsize=22, weight="bold", va="top")
    debug = ax.text(0.02, 0.02, "", transform=ax.transAxes, fontsize=8, color="#666666")
    (la,) = ad.plot([], [], color=COLORS[Region.IN_A], label="get_dist_a()")
    (lb,) = ad.plot([], [], color=COLORS[Region.IN_B], label="get_dist_b()")
    ad.legend(loc="upper right")
    ad.set_xlabel("time (s)")
    ad.set_ylabel("distance")

    def frame(_):
        last = None
        for _ in range(per_frame):
            last = next(it, None)
            if last is None:
                ani.event_source.stop()
                break
            xs.append(last.x)
            ys.append(last.y)
            ts.append(last.t)
            das.append(last.dist_a)
            dbs.append(last.dist_b)
            while ts and ts[0] < last.t - window_s:
                ts.popleft()
                das.popleft()
                dbs.popleft()
        if last is not None:
            trail_line.set_data(xs, ys)
            dot.set_data([last.x], [last.y])
            dot.set_color(COLORS[last.estimate])
            status.set_text(last.estimate.value)
            status.set_color(COLORS[last.estimate])
            debug.set_text(f"t={last.t:6.1f}s  speed={last.speed:4.2f}  "
                           f"(hidden truth: {last.truth.value})")
            la.set_data(ts, das)
            lb.set_data(ts, dbs)
            ad.set_xlim(max(0, last.t - window_s), max(window_s, last.t))
            ad.set_ylim(0, max(1.0, max(max(das), max(dbs)) * 1.1))
        return trail_line, dot, status, debug, la, lb

    ani = FuncAnimation(fig, frame, interval=1000 / fps, blit=False, cache_frame_data=False)
    fig.tight_layout()
    plt.show()
