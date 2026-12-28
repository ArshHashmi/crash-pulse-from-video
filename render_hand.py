"""
render_hand.py - "engineer's desktop" render of a crash_forces.py analysis.

Left: the source video with a thin tracking crosshair and the wheelbase scale line.
Below it: a macOS-style terminal showing the script's real output, with a live readout line.
Right: a MATLAB-style figure (white, boxed axes, Helvetica-metric font) with x(t), v(t), a(t).

Usage:
  python render_hand.py --video in.mp4 --points pts.json --capture-fps 1000 --wheelbase 2.76 \
      --t-offset-ms 28 --out crash_hand.mp4 --ref-mph 35.0
"""
import argparse
import json
import math
import os
import sys

import cv2
import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from PIL import Image, ImageDraw, ImageFont  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crash_forces import track, kinematics, pulse_stats, scale_points, approach_speed, MPH  # noqa: E402

MPL_FONTS = os.path.join(matplotlib.get_data_path(), "fonts", "ttf")


def first_font(*names):
    """First font that exists on this machine. The last name is one that ships with matplotlib."""
    for n in names:
        try:
            ImageFont.truetype(n, 12)
            return n
        except OSError:
            continue
    raise SystemExit("no usable font found")


SANS = first_font("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "arial.ttf", "Arial.ttf",
                  os.path.join(MPL_FONTS, "DejaVuSans.ttf"))
SANS_B = first_font("/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf", "arialbd.ttf", "Arial Bold.ttf",
                    os.path.join(MPL_FONTS, "DejaVuSans-Bold.ttf"))
MONO = os.path.join(MPL_FONTS, "DejaVuSansMono.ttf")
M_BLUE, M_ORANGE, M_RED = "#0072BD", "#D95319", "#A2142F"


def font(path, size):
    return ImageFont.truetype(path, size)


F_LABEL = font(SANS_B, 17)
F_SMALL = font(SANS, 15)
F_MONO = font(MONO, 17)
F_MONO_S = font(MONO, 14)
F_TITLE = font(SANS, 14)


def text_shadow(draw, xy, s, f, fill=(255, 255, 255)):
    x, y = xy
    draw.text((x + 1, y + 1), s, font=f, fill=(0, 0, 0))
    draw.text((x, y), s, font=f, fill=fill)


def annotate_video(frame_bgr, p, a_pt, b_pt, wb_mm, credit):
    img = frame_bgr.copy()
    yel = (0, 220, 255)  # BGR yellow
    x, y = int(round(p[0])), int(round(p[1]))
    cv2.line(img, (x - 18, y), (x - 5, y), yel, 1, cv2.LINE_AA)
    cv2.line(img, (x + 5, y), (x + 18, y), yel, 1, cv2.LINE_AA)
    cv2.line(img, (x, y - 18), (x, y - 5), yel, 1, cv2.LINE_AA)
    cv2.line(img, (x, y + 5), (x, y + 18), yel, 1, cv2.LINE_AA)
    cv2.rectangle(img, (x - 9, y - 9), (x + 9, y + 9), yel, 1, cv2.LINE_AA)
    # wheelbase scale line, under the wheels
    ya = int(max(a_pt[1], b_pt[1]) + 92)
    ax, bx = int(a_pt[0]), int(b_pt[0])
    w = (235, 235, 235)
    for xx, yy in ((ax, int(a_pt[1])), (bx, int(b_pt[1]))):
        cv2.line(img, (xx, yy + 60), (xx, ya + 6), w, 1, cv2.LINE_AA)
    cv2.line(img, (ax, ya), (bx, ya), w, 1, cv2.LINE_AA)
    for xx, d in ((ax, 1), (bx, -1)):
        cv2.line(img, (xx, ya), (xx + 8 * d, ya - 4), w, 1, cv2.LINE_AA)
        cv2.line(img, (xx, ya), (xx + 8 * d, ya + 4), w, 1, cv2.LINE_AA)
    pil = Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))
    d = ImageDraw.Draw(pil)
    text_shadow(d, (x + 14, y - 34), "T1", F_LABEL, (255, 220, 0))
    lab = f"{wb_mm:.0f} mm"
    tw = d.textlength(lab, font=F_SMALL)
    mx = (ax + bx) / 2
    d.rectangle([mx - tw / 2 - 6, ya - 10, mx + tw / 2 + 6, ya + 10], fill=(20, 20, 20))
    d.text((mx - tw / 2, ya - 9), lab, font=F_SMALL, fill=(235, 235, 235))
    tw = d.textlength(credit, font=F_SMALL)
    d.rectangle([8, 8, 24 + tw, 32], fill=(0, 0, 0))
    d.text((16, 11), credit, font=F_SMALL, fill=(230, 230, 230))
    return cv2.cvtColor(np.array(pil), cv2.COLOR_RGB2BGR)


def terminal(w, h, lines, live, cursor_on):
    """macOS Terminal look: title bar with the three dots, dark body, Menlo-like mono font."""
    img = Image.new("RGB", (w, h), (30, 30, 30))
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, w, 30], fill=(56, 56, 58))
    for k, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
        d.ellipse([14 + k * 22, 9, 26 + k * 22, 21], fill=c)
    title = "crash-forces — python3 — 120×24"
    tw = d.textlength(title, font=F_TITLE)
    d.text(((w - tw) / 2, 7), title, font=F_TITLE, fill=(200, 200, 200))
    y = 44
    for s, col in lines:
        d.text((16, y), s, font=F_MONO, fill=col)
        y += 25
    if live:
        d.text((16, y), live, font=F_MONO, fill=(230, 230, 230))
        y += 25
    if cursor_on:
        d.rectangle([16, y + 3, 26, y + 21], fill=(200, 200, 200))
    return cv2.cvtColor(np.array(img), cv2.COLOR_RGB2BGR)


class Figure:
    def __init__(self, t, x, v, a, pulse, title, w=640, h=1080):
        plt.rcParams.update({"font.family": ["Liberation Sans", "Arial", "DejaVu Sans"], "font.size": 11, "axes.linewidth": 0.8,
                             "xtick.direction": "in", "ytick.direction": "in", "xtick.top": True,
                             "ytick.right": True})
        self.t = t
        self.fig, self.axes = plt.subplots(3, 1, figsize=(w / 100, (h - 34) / 100), dpi=100, sharex=True)
        self.fig.patch.set_facecolor("white")
        self.w, self.h = w, h
        specs = [(x, M_BLUE, "Displacement (mm)"), (v, M_ORANGE, "Velocity (mph)"), (a, M_RED, "Deceleration (g)")]
        self.parts = []
        for ax, (y, col, lab) in zip(self.axes, specs):
            ax.set_facecolor("white")
            ax.grid(True, ls=":", color="#b0b0b0", lw=0.7)
            ax.set_ylabel(lab)
            pad = 0.08 * (np.nanmax(y) - np.nanmin(y) + 1e-9)
            ax.set_ylim(np.nanmin(y) - pad, np.nanmax(y) + pad)
            ax.set_xlim(t[0], t[-1])
            ax.axvline(0, color="k", lw=0.6, ls="--")
            if pulse:
                ax.axvspan(pulse["t_start_ms"], pulse["t_end_ms"], color="#000000", alpha=0.05, lw=0)
            ln, = ax.plot([], [], color=col, lw=1.4)
            dot, = ax.plot([], [], "o", color=col, ms=4)
            self.parts.append((ln, dot, y))
        self.axes[0].set_title(title, fontsize=11)
        self.axes[2].set_xlabel("Time from barrier contact (ms)")
        ip = int(np.nanargmax(a))
        self.peak = (t[ip], a[ip])
        self.peak_txt = None
        self.fig.tight_layout(pad=1.2, h_pad=0.8)

    def frame(self, i):
        for ln, dot, y in self.parts:
            ln.set_data(self.t[:i + 1], y[:i + 1])
            dot.set_data([self.t[i]], [y[i]])
        if self.t[i] >= self.peak[0] and self.peak_txt is None:
            ax = self.axes[2]
            ax.plot([self.peak[0]], [self.peak[1]], "kv", ms=5)
            self.peak_txt = ax.text(self.peak[0] + 12, self.peak[1] * 0.95,
                                    f"peak {self.peak[1]:.1f} g at {self.peak[0]:.0f} ms", fontsize=10)
        self.fig.canvas.draw()
        body = cv2.cvtColor(np.asarray(self.fig.canvas.buffer_rgba()), cv2.COLOR_RGBA2BGR)
        # figure window chrome
        win = Image.new("RGB", (self.w, self.h), (236, 236, 236))
        d = ImageDraw.Draw(win)
        d.rectangle([0, 0, self.w, 33], fill=(228, 228, 228))
        d.line([0, 33, self.w, 33], fill=(200, 200, 200))
        for k, c in enumerate([(255, 95, 86), (255, 189, 46), (39, 201, 63)]):
            d.ellipse([14 + k * 22, 11, 26 + k * 22, 23], fill=c)
        tt = "Figure 1: crash pulse"
        tw = d.textlength(tt, font=F_TITLE)
        d.text(((self.w - tw) / 2, 9), tt, font=F_TITLE, fill=(60, 60, 60))
        out = cv2.cvtColor(np.array(win), cv2.COLOR_RGB2BGR)
        out[34:34 + body.shape[0], 0:body.shape[1]] = body[:self.h - 34, :self.w]
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True)
    ap.add_argument("--points", required=True)
    ap.add_argument("--capture-fps", type=float, default=1000)
    ap.add_argument("--wheelbase", type=float, default=2.76)
    ap.add_argument("--t-offset-ms", type=float, default=0)
    ap.add_argument("--window-ms", type=float, default=25)
    ap.add_argument("--out", default="crash_hand.mp4")
    ap.add_argument("--ref-mph", type=float, default=None)
    ap.add_argument("--video-name", default="nhtsa_6826_right_overall.mp4")
    ap.add_argument("--title", default="NHTSA test 6826: 2010 BMW 328i xDrive Coupe, 35 mph frontal")
    ap.add_argument("--credit", default="Footage: NHTSA test 6826 (public). Tracking and analysis: mine.")
    ap.add_argument("--hold-s", type=float, default=3.5)
    args = ap.parse_args()

    with open(args.points) as f:
        pts = json.load(f)
    pts = scale_points(pts, args.video)
    pts.pop("head", None)
    (ax_, ay_), (bx_, by_) = pts["scale"]
    ppm = math.hypot(bx_ - ax_, by_ - ay_) / args.wheelbase
    p = track(args.video, pts)["body"]
    dt = 1 / args.capture_fps
    n = len(p)
    t = np.arange(n) * dt - args.t_offset_ms / 1000
    pos, vel, acc = kinematics(p, ppm, dt, args.window_ms / 1000)
    edge = max(3, int(round(args.window_ms / 1000 / dt)))
    i_imp = int(np.argmin(np.abs(t)))
    v0 = approach_speed(vel, t, edge)
    pulse = pulse_stats(t, vel, acc, v0, edge)
    for arr in (vel, acc):
        arr[:edge] = arr[edge]
        arr[n - edge:] = arr[n - edge - 1]
    x_mm = (pos - pos[i_imp]) * 1000
    v_mph, a_g, t_ms = vel / MPH, -acc, t * 1000
    if pulse:
        pulse["t_start_ms"], pulse["t_end_ms"] = pulse["t_start"] * 1000, pulse["t_end"] * 1000
    ip = int(np.nanargmax(a_g))
    crush = float(np.max(x_mm))

    G = (120, 220, 120)
    W = (220, 220, 220)
    DIMC = (150, 150, 150)
    head = [("~/crash-forces % python3 crash_forces.py \\", W),
            (f"    --video {args.video_name} \\", W),
            (f"    --capture-fps {args.capture_fps:.0f} --wheelbase {args.wheelbase:.2f}", W),
            (f"scale   {ppm:.1f} px/m   (wheelbase {args.wheelbase * 1000:.0f} mm)", DIMC),
            (f"timing  {args.capture_fps:.0f} fps camera, t=0 at barrier contact", DIMC),
            ("track   T1 rocker panel, KLT optical flow", DIMC)]
    diff = f"{(v0 / MPH - args.ref_mph) / args.ref_mph * 100:+.1f}%" if args.ref_mph else ""
    result = [("", W), ("done.", G),
              (f"peak deceleration   {a_g[ip]:.1f} g at {t_ms[ip]:.0f} ms", W),
              (f"crash pulse         {pulse['duration_ms']:.0f} ms, mean {pulse['avg_g']:.1f} g", W),
              (f"impact speed        {v0 / MPH:.1f} mph"
               + (f"  (NHTSA {args.ref_mph:.1f} mph, {diff})" if args.ref_mph else ""), W),
              (f"dynamic crush       {crush:.0f} mm", W)]

    # tracking ran at the video's own size; the overlay is drawn at 1280x720
    cap = cv2.VideoCapture(args.video)
    k = np.array([1280 / cap.get(cv2.CAP_PROP_FRAME_WIDTH), 720 / cap.get(cv2.CAP_PROP_FRAME_HEIGHT)])
    p = p * k
    pts["scale"] = (np.array(pts["scale"]) * k).tolist()

    fig = Figure(t_ms, x_mm, v_mph, a_g, pulse, args.title)
    fps_out = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_out, (1920, 1080))
    canvas = None
    for i in range(n):
        ok, f = cap.read()
        if not ok:
            break
        f = cv2.resize(f, (1280, 720))
        sh = np.array(p[i]) - np.array(p[0])
        a_pt = (pts["scale"][0][0] + sh[0], pts["scale"][0][1] + sh[1])
        b_pt = (pts["scale"][1][0] + sh[0], pts["scale"][1][1] + sh[1])
        vid = annotate_video(f, p[i], a_pt, b_pt, args.wheelbase * 1000, args.credit)
        live = (f"t={t_ms[i]:+7.1f} ms   x={x_mm[i]:6.0f} mm   v={v_mph[i]:6.1f} mph   a={a_g[i]:6.1f} g")
        canvas = np.full((1080, 1920, 3), 236, np.uint8)
        canvas[0:720, 0:1280] = vid
        canvas[720:1080, 0:1280] = terminal(1280, 360, head, live, (i // 4) % 2 == 0)
        canvas[0:1080, 1280:1920] = fig.frame(i)
        writer.write(canvas)
    # end: print results in the terminal and hold
    if canvas is not None:
        term = terminal(1280, 360, head[:3] + result, None, False)
        canvas[720:1080, 0:1280] = term
        for k in range(int(fps_out * args.hold_s)):
            if k == int(fps_out * 0.6):
                canvas[720:1080, 0:1280] = terminal(1280, 360, head[:3] + result, None, True)
            writer.write(canvas)
    writer.release()
    cap.release()
    print(json.dumps({"peak_g": round(float(a_g[ip]), 1), "v0_mph": round(v0 / MPH, 2),
                      "pulse_ms": round(pulse["duration_ms"]), "mean_g": round(pulse["avg_g"], 1),
                      "crush_mm": round(crush)}))


if __name__ == "__main__":
    main()
