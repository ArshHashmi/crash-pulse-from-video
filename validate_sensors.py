"""
validate_sensors.py - compare the video result with NHTSA's own accelerometers.

Uses the two floor sensors on the rear seat crossmember of test 6826 (channels 89 and 90, 10 kHz).
Get them from NHTSA (ASCII/EV5 data, 2 MB) and unzip:
  https://nrd-static.nhtsa.dot.gov/compress/ev/vehdb/v00000/v06800/v06826.zip

Usage:
  python validate_sensors.py --video-csv results/nhtsa6826_timeseries.csv --sensors v06826.089 v06826.090
"""
import argparse

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import savgol_filter

G, MPH = 9.80665, 0.44704


def integrate(y, dt):
    return np.concatenate([[0], np.cumsum((y[1:] + y[:-1]) / 2 * dt)])


def sensor(path, v0, window_s):
    """Acceleration -> speed -> position, then the same Savitzky-Golay filter the video goes through."""
    t, a = np.loadtxt(path).T  # seconds, g (negative = slowing down)
    dt = (t[-1] - t[0]) / (len(t) - 1)
    i0 = int(np.argmin(np.abs(t)))
    v = integrate(a * G, dt)
    v += v0 - v[i0]
    x = integrate(v, dt)
    x -= x[i0]
    decel = -savgol_filter(x, int(round(window_s / dt)) | 1, 3, deriv=2, delta=dt) / G
    return t * 1000, x * 1000, v / MPH, decel


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video-csv", required=True)
    ap.add_argument("--sensors", nargs="+", required=True)
    ap.add_argument("--impact-kph", type=float, default=56.3)
    ap.add_argument("--window-ms", type=float, default=25)
    ap.add_argument("--out", default="sensor_check.png")
    args = ap.parse_args()

    t, pos, vel, dec = np.genfromtxt(args.video_csv, delimiter=",", skip_header=1).T
    curves = [("video", t, (pos - pos[np.argmin(np.abs(t))]) * 1000, vel, dec, "#A2142F", "-")]
    for path, col in zip(args.sensors, ("#0072BD", "#4DBEEE")):
        curves.append((path.replace("\\", "/").split("/")[-1],
                       *sensor(path, args.impact_kph / 3.6, args.window_ms / 1000), col, "--"))
    fig, axes = plt.subplots(3, 1, figsize=(8, 9), sharex=True)
    for name, tt, x, v, a, col, ls in curves:
        m = (tt >= -10) & (tt <= 150)
        hit = tt >= 0
        print(f"{name:12s} crush {x[m].max():4.0f} mm   peak {a[m].max():4.1f} g at {tt[m][a[m].argmax()]:.0f} ms"
              f"   stopped at {tt[hit][np.argmax(v[hit] < 0)]:.0f} ms")
        label = "video" if name == "video" else f"NHTSA sensor {name[-3:]}"
        for ax, y in zip(axes, (x, v, a)):
            ax.plot(tt[m], y[m], color=col, ls=ls, lw=1.6, label=label)
    for ax, lab in zip(axes, ("Displacement (mm)", "Velocity (mph)", f"Deceleration (g), {args.window_ms:.0f} ms filter")):
        ax.set_ylabel(lab)
        ax.grid(True, ls=":", color="#b0b0b0")
    axes[0].legend(frameon=False)
    axes[2].set_xlabel("Time from barrier contact (ms)")
    axes[0].set_title("Video tracking vs NHTSA's floor accelerometers, test 6826", fontsize=11)
    fig.tight_layout()
    fig.savefig(args.out, dpi=130)


if __name__ == "__main__":
    main()
