#!/usr/bin/env python3
"""Finds the one spot in a driving video that isn't moving, which is where the car's going. No training, and no peeking at the answers.

  python3 still_point.py labeled/ out/        then: python3 eval.py out/

For each pair of frames: follow a few hundred corners, let them vote on which way the camera moved, and drop the ones that disagree (that's the
lorry). The camera's glued to the windscreen, so a video gets one answer, the middle of all its votes, leaning slightly with the last few seconds.
"""
import glob, os, sys
import cv2, numpy as np
F, CX, CY = 910.0, 582.0, 437.0; K = np.array([[F, 0, CX], [0, F, CY], [0, 0, 1]])

def votes(path):
    """One (pitch, yaw) for each frame, or nan where there wasn't enough movement to say."""
    cap = cv2.VideoCapture(path); out = []; before = pts = None
    while True:
        ok, im = cap.read()
        if not ok: return np.array(out)
        g = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY); v = (np.nan, np.nan)
        if before is not None and pts is not None and len(pts) > 40:
            to, a, _ = cv2.calcOpticalFlowPyrLK(before, g, pts, None, winSize=(21, 21), maxLevel=4); back, b, _ = cv2.calcOpticalFlowPyrLK(g, before, to, None, winSize=(21, 21), maxLevel=4)
            good = (a[:, 0] == 1) & (b[:, 0] == 1) & (np.linalg.norm(pts - back, axis=2)[:, 0] < .7); p, q = pts[good][:, 0], to[good][:, 0]
            if len(p) > 40 and np.median(np.linalg.norm(q - p, axis=1)) > 1.0:
                E, m = cv2.findEssentialMat(p, q, K, method=cv2.RANSAC, prob=.999, threshold=.6)
                if E is not None and E.shape == (3, 3):
                    n, _, t, _ = cv2.recoverPose(E, p, q, K, mask=m); t = t[:, 0] * (1 if t[2] > 0 else -1)     # a car goes forwards
                    if n > 30 and t[2] > .9: v = (-np.arctan2(t[1], t[2]), np.arctan2(t[0], t[2]))     # comma counts pitch upwards
        out.append(v); before = g; mask = np.zeros_like(g); mask[60:640] = 255; pts = cv2.goodFeaturesToTrack(g, 700, .004, 14, mask=mask)

def settle(v, lean=.25, window=200):
    """The middle of the whole video, plus a quarter of whatever the last ten seconds think."""
    whole = np.nanmedian(v, 0); r = np.empty_like(v)
    for i in range(len(v)):
        near = v[max(0, i - window // 2): i + window // 2]; r[i] = whole + lean * (np.nanmedian(near, 0) - whole) if np.isfinite(near).any(0).all() else whole
    return r

if __name__ == "__main__":
    src, dst = sys.argv[1:3]; os.makedirs(dst, exist_ok=True)
    for p in sorted(glob.glob(src + "/*.hevc")):
        n = os.path.basename(p)[:-5]; v = votes(p); np.save(f"{dst}/{n}-votes.npy", v); r = settle(v); np.savetxt(f"{dst}/{n}.txt", r); print(n, len(v), "frames,", int(np.isfinite(v[:, 0]).sum()), "had something to say. Pitch %.2f, yaw %.2f degrees" % tuple(np.degrees(np.nanmedian(v, 0))), flush=True)
