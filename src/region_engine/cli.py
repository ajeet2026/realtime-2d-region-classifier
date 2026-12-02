"""Command line interface: `region-engine --config configs/default.toml`."""
from __future__ import annotations

import argparse
import sys
import time

from .config import ConfigError, load_config, with_overrides
from .simulation import Simulation, summarize


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="region-engine",
        description="Simulate a moving sensor and classify it as In A / In B / Outside "
                    "using only distance-to-boundary readings.")
    p.add_argument("-c", "--config", default="configs/default.toml", help="TOML config file")
    p.add_argument("--live", action="store_true",
                   help="open a live animated window (needs matplotlib)")
    p.add_argument("--realtime", action="store_true",
                   help="console mode: wait dt/time_scale between readings")
    p.add_argument("-v", "--verbose", action="store_true",
                   help="console mode: print every reading")
    p.add_argument("--serve", action="store_true",
                   help="start a web viewer at http://localhost:PORT (no extra packages needed)")
    p.add_argument("--host", default="127.0.0.1", help="--serve: address to listen on")
    p.add_argument("--port", type=int, default=8000, help="--serve: port (default 8000)")
    p.add_argument("--save-plot", metavar="FILE",
                   help="save a picture of the whole run (needs matplotlib)")
    p.add_argument("--seed", type=int, help="override simulation.seed")
    p.add_argument("--duration", type=float, help="override simulation.duration (seconds)")
    p.add_argument("--dt", type=float, help="override simulation.dt (seconds)")
    p.add_argument("--noise", type=float, help="override sensor.noise_std")
    p.add_argument("--time-scale", type=float, help="override simulation.time_scale")
    return p


def _console_run(sim: Simulation, realtime: bool, verbose: bool) -> list:
    cfg = sim.cfg
    period = cfg.simulation.dt / cfg.simulation.time_scale
    ticks, last = [], None
    start = time.perf_counter()
    print(f"Starting in '{cfg.classifier.initial.value}'. Press Ctrl+C to stop.")
    try:
        for tk in sim.ticks():
            ticks.append(tk)
            if verbose:
                print(f"t={tk.t:7.2f}s  pos=({tk.x:6.2f},{tk.y:6.2f})  dA={tk.dist_a:5.2f}  "
                      f"dB={tk.dist_b:5.2f}  -> {tk.estimate.value}")
            elif last is not None and tk.estimate is not last:
                print(f"t={tk.t:7.2f}s  {last.value:>7} -> {tk.estimate.value:<7} "
                      f"at ({tk.x:5.2f}, {tk.y:5.2f})")
            last = tk.estimate
            if realtime:
                wait = start + (tk.index + 1) * period - time.perf_counter()
                if wait > 0:
                    time.sleep(wait)
    except KeyboardInterrupt:
        print("\nStopped by user.")
    except BrokenPipeError:  # e.g. output piped into `head`
        sys.exit(0)
    return ticks


def main(argv: list[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        cfg = with_overrides(load_config(args.config), seed=args.seed, duration=args.duration,
                             noise=args.noise, time_scale=args.time_scale, dt=args.dt)
        if args.serve:
            from .web import serve
            serve(cfg, args.host, args.port)
            return 0
        if args.live:
            from .viz import run_live
            run_live(cfg)
            return 0
        sim = Simulation(cfg)
        ticks = _console_run(sim, args.realtime, args.verbose)
        if args.save_plot:
            from .viz import save_plot
            save_plot(cfg, ticks, args.save_plot)
            print(f"Saved plot to {args.save_plot}")
    except ConfigError as exc:
        print(f"Config error: {exc}", file=sys.stderr)
        return 2
    except ImportError as exc:
        print(f"{exc}\nInstall the plotting extra:  pip install 'region-engine[viz]'",
              file=sys.stderr)
        return 3

    if ticks:
        s = summarize(ticks, cfg.simulation.dt)
        print("\n--- summary (checked against the hidden ground truth) ---")
        print(f"readings: {s['ticks']}   mean speed: {s['mean_speed']:.2f}")
        print(f"accuracy: {s['accuracy']:.2%}   "
              f"longest wrong stretch: {s['longest_wrong_run_s']:.2f}s")
        print(f"region changes: true {s['true_transitions']}, detected {s['detected_transitions']}")
    return 0
