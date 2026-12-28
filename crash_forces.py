"""
crash_forces.py - measure crash deceleration (G) from a slow-motion crash test video.

Concept project. Values are estimates from video, not IIHS data. Not affiliated with IIHS.

How it works:
  1. Scale: two points a known distance apart on the car (e.g. front and rear wheel
     centers = the wheelbase) give pixels per meter.
  2. Tracking: a point on the car's rigid rear section (rear wheel hub, a marker on the
     C-pillar) and optionally the dummy's head are tracked frame by frame with pyramidal
     Lucas-Kanade optical flow (sub-pixel), re-anchored by template matching if it drifts.
  3. Time: slow-mo playback fps is not the capture fps. Either pass --capture-fps, or pass
     the official test speed (--impact-mph, e.g. 40 for IIHS frontal tests): the car's
     measured pre-impact speed in pixels per frame is matched to it to recover real time.
  4. Physics: position is smoothed with a Savitzky-Golay filter, then differentiated for
     velocity and acceleration (in g). Reports peak and average G over the crash pulse,
     delta-v, pulse duration, and (head only, rough) HIC-15.
  5. Render: original video with the tracked points and a trail, next to a live graph of
     velocity and G with a moving cursor. Also writes a CSV and a PNG chart.

Usage:
  pip install opencv-python numpy scipy
  # pick points by clicking (writes points.json), then run
  python crash_forces.py --video iihs.mp4 --pick --out crash.mp4 --impact-mph 40 --wheelbase 2.81
  # or reuse points without clicking
  python crash_forces.py --video iihs.mp4 --points points.json --out crash.mp4 --impact-mph 40 --wheelbase 2.81
  # self-test on a simulated crash with known forces
  python crash_forces.py --selftest --out selftest.mp4
"""
import argparse
import csv
import json
import math

import cv2
import numpy as np
from scipy.signal import savgol_filter

G = 9.80665
MPH = 0.44704

# ------------------------------------------------------------------ point picking
def pick_points(frame, want_head=True):
    labels = ["scale A (front wheel center)", "scale B (rear wheel center)",
              "car body point to track (rear wheel hub / pillar marker)"]
    if want_head:
        labels.append("dummy head (press Enter to skip)")
    pts = []

    def cb(ev, x, y, *_):
        if ev == cv2.EVENT_LBUTTONDOWN and len(pts) < len(labels):
            pts.append([x, y])

    win = "click points (Enter = done, r = reset)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(win, cb)
    while True:
        v = frame.copy()
        for i, p in enumerate(pts):
            cv2.circle(v, tuple(p), 6, (0, 255, 255), -1)
            cv2.putText(v, labels[i].split(" (")[0], (p[0] + 8, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                        (0, 255, 255), 2)
        if len(pts) < len(labels):
            cv2.putText(v, "click: " + labels[len(pts)], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.imshow(win, v)
        k = cv2.waitKey(20) & 0xFF
        if k == ord("r"):
            pts.clear()
        if k in (10, 13) and len(pts) >= 3:
            break
        if k == 27:
            raise SystemExit("cancelled")
    cv2.destroyAllWindows()
    out = {"scale": pts[:2], "body": pts[2]}
    if len(pts) > 3:
        out["head"] = pts[3]
    return out


# ------------------------------------------------------------------ tracking
class PointTracker:
    def __init__(self, gray, pt, patch=31):
        self.p = np.array([[pt]], np.float32)
        self.prev = gray
        h = patch // 2
        x, y = int(pt[0]), int(pt[1])
        self.tpl = gray[max(0, y - h):y + h + 1, max(0, x - h):x + h + 1].copy()
        self.h = h
        self.lk = dict(winSize=(31, 31), maxLevel=4,
                       criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01))

    def step(self, gray):
        nxt, st, err = cv2.calcOpticalFlowPyrLK(self.prev, gray, self.p, None, **self.lk)
        ok = st is not None and st[0][0] == 1
        if ok:
            # forward-backward check catches drift
            back, st2, _ = cv2.calcOpticalFlowPyrLK(gray, self.prev, nxt, None, **self.lk)
            ok = st2[0][0] == 1 and np.linalg.norm(back - self.p) < 1.0
        if not ok:
            nxt = self._rematch(gray)
        self.p, self.prev = nxt.astype(np.float32), gray
        return self.p[0, 0].copy()

    def _rematch(self, gray):
        x, y = self.p[0, 0]
        r = 4 * self.h
        x0, y0 = int(max(0, x - r)), int(max(0, y - r))
        win = gray[y0:int(y + r), x0:int(x + r)]
        if win.shape[0] <= self.tpl.shape[0] or win.shape[1] <= self.tpl.shape[1]:
            return self.p
        res = cv2.matchTemplate(win, self.tpl, cv2.TM_CCOEFF_NORMED)
        _, _, _, loc = cv2.minMaxLoc(res)
        return np.array([[[x0 + loc[0] + self.h, y0 + loc[1] + self.h]]], np.float32)


def track(video, points, start=0, end=None):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    ok, f0 = cap.read()
    if not ok:
        raise SystemExit("can't read video")
    g0 = cv2.cvtColor(f0, cv2.COLOR_BGR2GRAY)
    names = ["body"] + (["head"] if "head" in points else [])
    trackers = {n: PointTracker(g0, points[n]) for n in names}
    paths = {n: [list(points[n])] for n in names}
    i = start
    while True:
        if end is not None and i >= end:
            break
        ok, f = cap.read()
        if not ok:
            break
        g = cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for n in names:
            paths[n].append(list(trackers[n].step(g)))
        i += 1
    cap.release()
    return {n: np.array(p, float) for n, p in paths.items()}


# ------------------------------------------------------------------ physics
def kinematics(path_px, px_per_m, dt, window_s=0.025):
    """Displacement along the direction of travel (m), velocity (m/s), accel (g)."""
    d = path_px - path_px[0]
    direction = d[min(len(d) - 1, 5)]  # initial direction of motion
    if np.linalg.norm(direction) < 1e-6:
        direction = np.array([1.0, 0.0])
    u = direction / np.linalg.norm(direction)
    s = (d @ u) / px_per_m
    win = max(7, int(round(window_s / dt)) | 1)
    win = min(win, (len(s) // 2) * 2 - 1)
    pos = savgol_filter(s, win, 3)
    vel = savgol_filter(s, win, 3, deriv=1, delta=dt)
    acc = savgol_filter(s, win, 3, deriv=2, delta=dt) / G
    return pos, vel, acc


def scale_points(points, video):
    """Clicked points belong to one video size. If the json has frame_size and this copy of the
    video is a different size, rescale them (NHTSA's own MP4 is 1536x864, for example)."""
    pts = {k: v for k, v in points.items() if k in ("scale", "body", "head")}
    if "frame_size" not in points:
        return pts
    cap = cv2.VideoCapture(video)
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    k = np.array([w / points["frame_size"][0], h / points["frame_size"][1]])
    return {n: (np.array(v, float) * k).tolist() for n, v in pts.items()}


def approach_speed(vel, t, edge):
    """Median speed before impact (m/s). Needs t=0 at contact; without it, uses the first clean frames."""
    i_imp = int(np.argmin(np.abs(t)))
    if i_imp > edge // 2 + 3:
        return float(np.median(vel[edge // 2:i_imp]))
    if len(vel) > edge + 10:
        return float(np.median(vel[edge:edge + 10]))
    return float(vel.max())


def preimpact_px_per_frame(path_px, n=8):
    d = np.diff(path_px[:n + 1], axis=0)
    return float(np.median(np.linalg.norm(d, axis=1)))


def pulse_stats(t, vel, acc_g, v0, edge=0):
    """Crash pulse from the velocity curve (more robust than thresholding noisy G):
    starts when speed falls below 97% of the approach speed and stays below,
    ends when speed is under 5% of it. Ignores `edge` samples at both ends (filter edge effects)."""
    n = len(vel)
    lo, hi = edge, n - edge
    if hi - lo < 5:
        return None
    below = vel < 0.97 * v0
    i0 = None
    for i in range(lo, hi):
        if below[i] and below[i:min(hi, i + 10)].all():
            i0 = max(lo, i - 1)
            break
    if i0 is None:
        return None
    stop = np.where(vel[i0:hi] < 0.05 * v0)[0]
    i1 = i0 + (stop[0] if len(stop) else int(np.argmin(vel[i0:hi])))
    i1 = max(i1, i0 + 1)
    dur = t[i1] - t[i0]
    dv_main = vel[i0] - vel[i1]
    decel = -acc_g
    return {"t_start": float(t[i0]), "t_end": float(t[i1]),
            "t_start_ms": float(t[i0] * 1000), "t_end_ms": float(t[i1] * 1000), "duration_ms": dur * 1000,
            "peak_g": float(decel[i0:i1 + 1].max()), "avg_g": float(dv_main / dur / G) if dur > 0 else 0.0,
            "delta_v_mph": float((v0 - vel[i1]) / MPH), "i0": int(i0), "i1": int(i1)}


def hic15(t, acc_g):
    """Head Injury Criterion over any 15 ms window. Very rough from video; for illustration."""
    a = np.abs(acc_g)
    dt = t[1] - t[0]
    cum = np.concatenate([[0], np.cumsum(a) * dt])
    best, n = 0.0, len(a)
    w = max(1, int(round(0.015 / dt)))
    for i in range(n):
        for j in range(i + 1, min(n, i + w) + 1):
            T = (j - i) * dt
            avg = (cum[j] - cum[i]) / T
            best = max(best, T * avg ** 2.5)
    return best


# ------------------------------------------------------------------ rendering
def graph_panel(w, h, t, series, cursor_i, pulse, title):
    """series: list of (label, values, color, unit, ymin, ymax)."""
    img = np.full((h, w, 3), (28, 26, 24), np.uint8)
    cv2.putText(img, title, (24, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (235, 235, 235), 2, cv2.LINE_AA)
    n = len(series)
    top, bottom, left, right = 90, h - 30, 70, w - 30
    band = (bottom - top) // n
    t0, t1 = t[0], t[-1]
    X = lambda tt: int(left + (tt - t0) / (t1 - t0 + 1e-9) * (right - left))
    for k, (label, vals, col, unit, lo, hi) in enumerate(series):
        y0, y1 = top + k * band + 10, top + (k + 1) * band - 25
        Y = lambda v: int(y1 - (v - lo) / (hi - lo + 1e-9) * (y1 - y0))
        cv2.rectangle(img, (left, y0), (right, y1), (55, 52, 50), 1)
        if lo < 0 < hi:
            cv2.line(img, (left, Y(0)), (right, Y(0)), (70, 68, 65), 1)
        if pulse:
            cv2.rectangle(img, (X(pulse["t_start"]), y0), (X(pulse["t_end"]), y1), (45, 45, 60), -1)
        pts = np.array([[X(t[i]), Y(vals[i])] for i in range(len(t))], np.int32)
        cv2.polylines(img, [pts[:cursor_i + 1]], False, col, 2, cv2.LINE_AA)
        cv2.polylines(img, [pts[cursor_i:]], False, tuple(c // 3 for c in col), 1, cv2.LINE_AA)
        cv2.circle(img, tuple(pts[cursor_i]), 5, col, -1, cv2.LINE_AA)
        cv2.putText(img, f"{label}: {vals[cursor_i]:.1f} {unit}", (left, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX,
                    0.6, col, 1, cv2.LINE_AA)
        for v in (lo, hi):
            cv2.putText(img, f"{v:.0f}", (10, Y(v) + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 150, 150), 1)
    cv2.putText(img, f"t = {(t[cursor_i]) * 1000:.0f} ms after impact", (24, 64), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                (200, 200, 200), 1, cv2.LINE_AA)
    return img


def render(video, paths, start, t, results, out, title, footer, panel_w=None, extra_line=None):
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_FRAMES, start)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    W, H = int(cap.get(3)), int(cap.get(4))
    panel_w = panel_w or int(H * 0.9)
    body = results["body"]
    series = [("car speed", body["vel"] / MPH, (255, 190, 80), "mph", min(0, body["vel"].min() / MPH * 1.2),
               max(5, body["vel"].max() / MPH * 1.15)),
              ("car deceleration", -body["acc"], (80, 120, 255), "g", min(-5, (-body["acc"]).min() * 1.1),
               max(10, (-body["acc"]).max() * 1.15))]
    if "head" in results:
        hd = results["head"]
        series.append(("head deceleration", -hd["acc"], (120, 255, 160), "g", min(-5, (-hd["acc"]).min() * 1.1),
                       max(10, (-hd["acc"]).max() * 1.15)))
    writer = None
    trail = {n: [] for n in paths}
    for i in range(len(t)):
        ok, f = cap.read()
        if not ok:
            break
        for n, p in paths.items():
            trail[n].append(tuple(int(v) for v in p[i]))
            col = (80, 200, 255) if n == "body" else (120, 255, 160)
            if len(trail[n]) > 1:
                cv2.polylines(f, [np.array(trail[n][-60:], np.int32)], False, col, 2, cv2.LINE_AA)
            cv2.circle(f, trail[n][-1], 8, col, 2, cv2.LINE_AA)
        (fw, fh), _ = cv2.getTextSize(footer, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        cv2.rectangle(f, (10, 10), (30 + fw, 22 + fh), (0, 0, 0), -1)
        cv2.putText(f, footer, (20, 16 + fh), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (240, 240, 240), 1, cv2.LINE_AA)
        panel = graph_panel(panel_w, H, t, series, i, body.get("pulse"), title)
        frame = np.hstack([f, panel])
        if writer is None:
            writer = cv2.VideoWriter(out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (frame.shape[1], frame.shape[0]))
        writer.write(frame)
    # hold the last frame 2 s with the summary
    if writer is not None:
        p = body.get("pulse") or {}
        lines = [f"Peak: {p.get('peak_g', 0):.0f} g   Average: {p.get('avg_g', 0):.0f} g",
                 f"Crash pulse: {p.get('duration_ms', 0):.0f} ms   Delta-v: {p.get('delta_v_mph', 0):.0f} mph"]
        if extra_line:
            lines.append(extra_line)
        if "head" in results and results["head"].get("hic15") is not None:
            lines.append(f"Head peak: {results['head']['pulse_peak']:.0f} g   HIC-15 (rough): "
                         f"{results['head']['hic15']:.0f}")
        last = frame.copy()
        overlay = last.copy()
        cv2.rectangle(overlay, (0, H // 2 - 80), (last.shape[1], H // 2 + 40 * len(lines)), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.6, last, 0.4, 0, dst=last)
        for k, ln in enumerate(lines):
            cv2.putText(last, ln, (40, H // 2 - 30 + k * 45), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 255), 2,
                        cv2.LINE_AA)
        for _ in range(int(fps * 2.5)):
            writer.write(last)
        writer.release()
    cap.release()


def chart_png(t, results, path):
    body = results["body"]
    w, h = 1200, 700
    series = [("car speed", body["vel"] / MPH, (255, 190, 80), "mph", min(0, body["vel"].min() / MPH * 1.2),
               max(5, body["vel"].max() / MPH * 1.15)),
              ("car deceleration", -body["acc"], (80, 120, 255), "g", min(-5, (-body["acc"]).min() * 1.1),
               max(10, (-body["acc"]).max() * 1.15))]
    if "head" in results:
        hd = results["head"]
        series.append(("head deceleration", -hd["acc"], (120, 255, 160), "g", min(-5, (-hd["acc"]).min() * 1.1),
                       max(10, (-hd["acc"]).max() * 1.15)))
    imax = int(np.argmax(-body["acc"]))
    cv2.imwrite(path, graph_panel(w, h, t, series, imax, body.get("pulse"), "Crash pulse from video"))


# ------------------------------------------------------------------ self-test
def make_selftest(path, capture_fps=1000, play_fps=30, v0_mph=40.0, peak_g=24.0, pulse_ms=120.0,
                  head_peak_g=55.0, head_lag_ms=35.0, head_ms=60.0):
    """Car approaches at v0, then a half-sine pulse. Head decelerates later and harder."""
    W, H = 1280, 720
    px_per_m = 220.0
    dt = 1 / capture_fps
    T, A = pulse_ms / 1000, peak_g * G
    v0 = v0_mph * MPH
    # make the pulse remove exactly v0: dv = 2AT/pi
    A = v0 * math.pi / (2 * T)
    Th = head_ms / 1000
    Ah = v0 * math.pi / (2 * Th)
    n_pre, n = 40, int(40 + (T + 0.06) * capture_fps)
    xs, xh = [0.0], [0.0]
    vc, vh = v0, v0
    t_imp = n_pre * dt
    for k in range(1, n):
        tt = k * dt
        a = -A * math.sin(math.pi * (tt - t_imp) / T) if t_imp <= tt <= t_imp + T else 0.0
        th = tt - t_imp - head_lag_ms / 1000
        ah = -Ah * math.sin(math.pi * th / Th) if 0 <= th <= Th else 0.0
        vc = max(0.0, vc + a * dt)
        vh = max(0.0, vh + ah * dt)  # head keeps v0 until its belt/airbag loads it (lag), then stops
        xs.append(xs[-1] + vc * dt)
        xh.append(xh[-1] + vh * dt)
    rng = np.random.default_rng(0)
    tex = (rng.random((H, W)) * 60 + 90).astype(np.uint8)
    tex = cv2.GaussianBlur(cv2.cvtColor(tex, cv2.COLOR_GRAY2BGR), (5, 5), 0)
    vw = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), play_fps, (W, H))
    x_start = 100
    wheelbase_m = 2.8
    for k in range(n):
        f = tex.copy()
        cv2.rectangle(f, (1180, 150), (1280, 650), (60, 60, 70), -1)  # barrier
        cx = int(x_start + xs[k] * px_per_m)
        cv2.rectangle(f, (cx, 380), (cx + 900, 540), (180, 60, 40), -1)  # body
        for wx in (cx + 150, cx + 150 + int(wheelbase_m * px_per_m)):
            cv2.circle(f, (wx, 545), 55, (30, 30, 30), -1)
            cv2.circle(f, (wx, 545), 12, (230, 230, 230), -1)
        # marker on the body for tracking
        cv2.circle(f, (cx + 120, 440), 10, (255, 255, 255), -1)
        cv2.circle(f, (cx + 120, 440), 4, (0, 0, 0), -1)
        hx = int(x_start + 500 + xh[k] * px_per_m)
        cv2.circle(f, (hx, 330), 34, (40, 170, 230), -1)
        cv2.circle(f, (hx, 330), 6, (0, 0, 0), -1)
        vw.write(f)
    vw.release()
    pts = {"scale": [[x_start + 150, 545], [x_start + 150 + int(wheelbase_m * px_per_m), 545]],
           "body": [x_start + 120, 440], "head": [x_start + 500, 330]}
    truth = {"capture_fps": capture_fps, "v0_mph": v0_mph, "car_peak_g": A / G, "car_avg_g": v0 / T / G,
             "pulse_ms": pulse_ms, "head_peak_g": Ah / G, "wheelbase_m": wheelbase_m}
    return pts, truth


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video")
    ap.add_argument("--points", help="json with scale [[x,y],[x,y]], body [x,y], optional head [x,y]")
    ap.add_argument("--pick", action="store_true", help="click the points on the first frame")
    ap.add_argument("--start", type=int, default=0, help="first frame (a few frames before impact)")
    ap.add_argument("--end", type=int, default=None, help="last frame")
    ap.add_argument("--wheelbase", type=float, default=2.81, help="meters between the two scale points")
    ap.add_argument("--capture-fps", type=float, default=None, help="real camera fps if known (e.g. 1000)")
    ap.add_argument("--impact-mph", type=float, default=40.0, help="official test speed, used if no capture fps")
    ap.add_argument("--t-offset-ms", type=float, default=0.0, help="time of impact within the clip (shown as t=0)")
    ap.add_argument("--window-ms", type=float, default=25.0, help="smoothing window; raise if graph is noisy")
    ap.add_argument("--out", default="crash_forces.mp4")
    ap.add_argument("--title", default="Crash forces, measured from video")
    ap.add_argument("--footer", default="Estimated from video. Concept project, not affiliated with NHTSA or IIHS.")
    ap.add_argument("--summary-line", default=None, help="extra line on the end card")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()

    truth = None
    if args.selftest:
        args.video = "selftest_input.mp4"
        points, truth = make_selftest(args.video)
        args.wheelbase = truth["wheelbase_m"]
        args.capture_fps = None  # recover time from the known speed, like a real video
        args.impact_mph = truth["v0_mph"]
    else:
        if not args.video:
            raise SystemExit("--video required")
        if args.pick:
            cap = cv2.VideoCapture(args.video)
            cap.set(cv2.CAP_PROP_POS_FRAMES, args.start)
            ok, f = cap.read()
            cap.release()
            points = pick_points(f)
            points["frame_size"] = [f.shape[1], f.shape[0]]
            with open("points.json", "w") as fh:
                json.dump(points, fh, indent=2)
            print("saved points.json")
        elif args.points:
            with open(args.points) as fh:
                points = json.load(fh)
        else:
            raise SystemExit("use --pick or --points")

    points = scale_points(points, args.video)
    (ax, ay), (bx, by) = points["scale"]
    px_per_m = math.hypot(bx - ax, by - ay) / args.wheelbase
    paths = track(args.video, points, args.start, args.end)

    if args.capture_fps:
        dt = 1 / args.capture_fps
        how = f"capture fps {args.capture_fps:g}"
    else:
        ppf = preimpact_px_per_frame(paths["body"])
        v0 = args.impact_mph * MPH
        dt = (ppf / px_per_m) / v0
        how = f"time scale from {args.impact_mph:g} mph test speed -> {1 / dt:.0f} fps equivalent"
    n = len(paths["body"])
    t = np.arange(n) * dt - args.t_offset_ms / 1000

    results = {}
    for name, p in paths.items():
        pos, vel, acc = kinematics(p, px_per_m, dt, args.window_ms / 1000)
        r = {"pos": pos, "vel": vel, "acc": acc}
        edge = max(3, int(round(args.window_ms / 1000 / dt)))
        v0_est = approach_speed(vel, t, edge)
        r["v0"], r["crush"] = v0_est, float(np.max(pos - pos[int(np.argmin(np.abs(t)))]))
        r["pulse"] = pulse_stats(t, vel, acc, max(v0_est, 1e-3), edge)
        # blank the filter edges so the graph doesn't show fake spikes
        for arr in (vel, acc):
            arr[:edge] = arr[edge]
            arr[n - edge:] = arr[n - edge - 1]
        if name == "head":
            r["hic15"] = hic15(t, acc)
            r["pulse_peak"] = float((-acc).max())
        results[name] = r

    base = args.out.rsplit(".", 1)[0]
    with open(base + ".csv", "w", newline="") as fh:
        w = csv.writer(fh)
        hdr = ["t_ms"] + [f"{n}_{k}" for n in results for k in ("pos_m", "vel_mph", "decel_g")]
        w.writerow(hdr)
        for i in range(n):
            row = [round(t[i] * 1000, 3)]
            for r in results.values():
                row += [round(r["pos"][i], 4), round(r["vel"][i] / MPH, 3), round(-r["acc"][i], 3)]
            w.writerow(row)
    chart_png(t, results, base + "_chart.png")
    render(args.video, paths, args.start, t, results, args.out, args.title, args.footer, extra_line=args.summary_line)

    summary = {"scale_px_per_m": round(px_per_m, 2), "timing": how}
    for name, r in results.items():
        p = r["pulse"] or {}
        summary[name] = {k: round(v, 1) for k, v in p.items() if k not in ("i0", "i1", "t_start", "t_end")}
        if args.t_offset_ms:
            summary[name]["approach_mph"] = round(r["v0"] / MPH, 1)
            summary[name]["dynamic_crush_mm"] = round(r["crush"] * 1000)
        if name == "head":
            summary[name]["hic15_rough"] = round(r["hic15"], 0)
    if truth:
        summary["truth"] = {k: round(v, 1) for k, v in truth.items()}
    with open(base + "_summary.json", "w") as fh:
        json.dump(summary, fh, indent=2)
    print(json.dumps(summary, indent=2))
    b = results["body"]["pulse"]
    if b:
        print("\ndone.")
        print(f"peak deceleration   {b['peak_g']:.1f} g")
        print(f"crash pulse         {b['duration_ms']:.0f} ms, mean {b['avg_g']:.1f} g")
        if args.t_offset_ms:
            print(f"impact speed        {results['body']['v0'] / MPH:.1f} mph")
            print(f"dynamic crush       {results['body']['crush'] * 1000:.0f} mm")


if __name__ == "__main__":
    main()
