# crash-pulse-from-video

Measuring a car's crash forces from nothing but a crash test video.

I drive a 2011 BMW 328i (E93). NHTSA crash-tested a 2010 328i xDrive coupe, same generation, at 35 mph into a rigid wall and filmed it at 1,000 fps. This repo tracks the car frame by frame and turns the footage into displacement, velocity and deceleration, then checks the result against NHTSA's own sensors and test report.

![NHTSA test 6826 analysis](results/nhtsa6826_frame.png)

## Results: NHTSA test 6826 (2010 BMW 328i xDrive Coupe, 35 mph NCAP frontal)

| | From video | NHTSA |
|---|---|---|
| Impact speed | 35.8 mph | 35.0 mph (56.3 km/h) |
| Forward travel after contact (dynamic crush) | 677 mm | 688 and 695 mm (floor accelerometers, integrated twice) |
| Peak deceleration, 25 ms filter | 46.7 g at 49 ms | 36.9 g at 57 ms and 37.4 g at 53 ms (same sensors, same filter) |
| Main crash pulse | 60 ms, mean 25.4 g | - |
| Rebound | 504 mm by end of clip, still moving | 545 mm final (test report) |

![video vs sensors](results/sensor_check.png)

**What holds up:** the position. Crush lands within 3% of the car's own accelerometers, and the curves have the same shape. The video has the car stopping a bit early, at 66 ms against 71 and 76 ms.

**What doesn't:** the peak g. With identical smoothing the video reads about 25% higher than the sensors. Acceleration is the second derivative of position, so small tracking errors get magnified. It also depends on the point you track: most body targets gave 41 to 49 g, the roof 38 g, and the front of the rocker, right behind the crush zone, 56 g. Treat the peak as an estimate.

NHTSA files this car as "328i". The sign in the footage says 328xi because it's the all-wheel-drive version, which the report also lists.

## How it works

1. **Scale:** click the front and rear wheel centers. The known wheelbase (2,760 mm) gives pixels per meter (285.9 px/m here).
2. **Track:** pyramidal Lucas-Kanade optical flow follows a target on the rocker panel with sub-pixel accuracy, with a forward-backward check and a template-matching fallback if it drifts.
3. **Time:** NHTSA's camera runs at 1,000 fps, so each frame is 1 ms. If you don't know the capture rate, the script can recover it from the official test speed instead.
4. **Physics:** position is smoothed with a Savitzky-Golay filter (25 ms window) and differentiated for velocity and acceleration. The crash pulse is found from the velocity curve.
5. **Render:** `render_hand.py` makes the side-by-side video: footage with the tracked point, a terminal readout and live plots.

## Run it

```bash
pip install -r requirements.txt

# analysis (click the points the first time with --pick)
python crash_forces.py --video nhtsa_6826_right_overall.mp4 --points examples/nhtsa6826_points.json \
  --capture-fps 1000 --wheelbase 2.76 --t-offset-ms 28 --out crash.mp4

# the video
python render_hand.py --video nhtsa_6826_right_overall.mp4 --points examples/nhtsa6826_points.json \
  --capture-fps 1000 --wheelbase 2.76 --t-offset-ms 28 --ref-mph 35.0 --out crash_final.mp4

# check the video against NHTSA's accelerometers (download link is in the script)
python validate_sensors.py --video-csv results/nhtsa6826_timeseries.csv --sensors v06826.089 v06826.090

# self-test on a simulated crash with known forces
python crash_forces.py --selftest --out selftest.mp4
```

Footage: NHTSA Vehicle Crash Test Database, test 6826, camera "RIGHT OVERALL" (use the Play/mp4 version). The video file isn't included in this repo. The example points rescale to whatever size you download; the numbers above are from a 1280x720 copy, and NHTSA's 1536x864 MP4 gives 46.6 g, 59 ms, 25.6 g and 677 mm.

## Validation on a simulated crash

A synthetic 40 mph crash with a known half-sine pulse, rendered at 1,000 fps and compressed to MP4:

| | Truth | Measured |
|---|---|---|
| Frame rate recovered from test speed | 1000 fps | 984 fps |
| Car peak deceleration | 23.9 g | 24.4 g |

## Limits

- One camera, so only motion in the image plane is measured.
- Peak g reads high against the real sensors (see above). Smoothing also hides very short spikes.
- The camera has a wide 20 mm lens and I don't correct its distortion, so the scale shifts slightly across the frame.
- The scale uses a 2,760 mm wheelbase; NHTSA measured 2,765 mm (0.2%).
- Video compression and the odd duplicated frame add noise.
- The dummy's head was tracked too, but through the side glass it was too noisy to report.

## Credits

Crash footage and test report: U.S. NHTSA (public). Built with OpenCV, NumPy, SciPy and Matplotlib.
Personal project. Not affiliated with NHTSA or BMW.
