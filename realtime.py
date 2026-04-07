"""
Real-time football match analyser.

Batch-pipeline features:
  • Camera movement compensation (Lucas-Kanade optical flow)
  • Per-player speed (km/h) + cumulative distance (m)
  • Ball interpolation

Pitch-analytics features (requires one-time calibration):
  • Real-world (metre) coordinates for every player and the ball
  • Shot detection  (ball speed + attacking zone + goal direction)
  • Pass / turnover tracking
  • Pressure intensity on ball-holder (opponent density within 5 m)
  • Zone analysis (how many attackers each team has in attacking third)
  • Danger-zone score (ball proximity to opponent's goal)
  • Fully data-driven "Likely to score" bar

Broadcast features:
  • Auto score OCR from broadcast overlay (easyocr, background thread)
  • GOAL! flash banner

Controls while running:
  q  – quit
  t  – toggle attack direction (if teams appear flipped)
  r  – delete calibration and re-calibrate on next run

Usage:
  python realtime.py "Input/match.mp4"
  python realtime.py "Input/match.mp4" 10 160 80
"""
import warnings, gc
warnings.filterwarnings('ignore', message=".*pin_memory.*")

import cv2
import numpy as np
import sys, os, re, math, time, threading, json, subprocess
from collections import deque
import torch
from ultralytics import YOLO
import supervision as sv

from teams_assigner.team_assigner import teamAssigner
from player_ball_assigner.player_ball_assigner import PlayerBallAssigner
from utils.bbox_utils import get_foot_position, measure_distance

# ── Multi-core CPU ──────────────────────────────────────────────────────────
_cores = os.cpu_count() or 4
torch.set_num_threads(_cores)
torch.set_num_interop_threads(max(1, _cores // 2))
os.environ['OMP_NUM_THREADS'] = str(_cores)
os.environ['MKL_NUM_THREADS'] = str(_cores)

# ── Constants ───────────────────────────────────────────────────────────────
TOP_H        = 52
PANEL_H      = 210
BAR_H        = 24
ALPHA        = 0.60
GOAL_DUR     = 90          # frames for GOAL! banner
CAL_FILE     = 'calibration.json'
M_PER_PX     = 0.10        # fallback if no calibration
SCORE_ROI    = (0, 0, 78, 44)

# Standard pitch dimensions (metres)
PITCH_LEN    = 105.0
PITCH_WID    = 68.0

# Known world x-positions of all vertical pitch lines (metres from left goal)
PITCH_VX = np.array([0.0, 16.5, 52.5, 88.5, 105.0])


# ════════════════════════════════════════════════════════════════════════════
# Pitch calibration  (auto-detect → confirm → fallback to manual click)
# ════════════════════════════════════════════════════════════════════════════
class _Calibrator:
    def __init__(self):
        self.pixel_pts = None
        self.real_pts  = None   # world-space counterparts (dynamic, not fixed)

    def load(self):
        if os.path.exists(CAL_FILE):
            with open(CAL_FILE) as f:
                d = json.load(f)
            self.pixel_pts = np.float32(d['pixel_pts'])
            self.real_pts  = np.float32(d['real_pts'])
            print(f"Calibration loaded from {CAL_FILE}  (press r to redo)")
            return True
        return False

    # ── Helper: pitch mask + white lines ─────────────────────────────────────
    @staticmethod
    def _pitch_lines(frame):
        h, w  = frame.shape[:2]
        hsv   = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        pitch = cv2.inRange(hsv, (25, 25, 40), (100, 255, 255))
        k     = np.ones((9, 9), np.uint8)
        pitch = cv2.morphologyEx(pitch, cv2.MORPH_CLOSE, k)
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        _, wh = cv2.threshold(gray, 150, 255, cv2.THRESH_BINARY)
        lm    = cv2.bitwise_and(wh, pitch)
        lm    = cv2.morphologyEx(lm, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        return lm, gray, h, w

    # ── Method 1: center circle + boundary lines ──────────────────────────────
    @staticmethod
    def _detect_from_circle(frame):
        """
        Find center circle + touchlines + any visible goal/penalty lines.
        Builds a multi-point homography and selects the best 4 reference points.
        Returns (pixel_pts 4×2, real_pts 4×2) or None.
        """
        lm, gray, h, w = _Calibrator._pitch_lines(frame)

        blurred = cv2.GaussianBlur(gray, (9, 9), 2)
        circles = cv2.HoughCircles(blurred, cv2.HOUGH_GRADIENT, dp=1,
                                   minDist=w // 4, param1=50, param2=18,
                                   minRadius=w // 70, maxRadius=w // 12)
        if circles is None:
            return None

        best = min(circles[0],
                   key=lambda c: (c[0] - w / 2) ** 2 + (c[1] - h / 2) ** 2)
        cx, cy = float(best[0]), float(best[1])
        if not (w * 0.05 < cx < w * 0.95 and h * 0.20 < cy < h * 0.85):
            return None

        segs = cv2.HoughLinesP(lm, 1, np.pi / 360, threshold=40,
                               minLineLength=max(60, w // 12),
                               maxLineGap=max(15, w // 50))
        if segs is None or len(segs) < 4:
            return None

        h_ys, v_xs = [], []
        for x1, y1, x2, y2 in segs[:, 0]:
            ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            if ang < 20 or ang > 160:
                if abs(x2 - x1) > w * 0.06:
                    h_ys.append((y1 + y2) / 2)
            elif 70 < ang < 110:
                if abs(y2 - y1) > h * 0.10:
                    v_xs.append((x1 + x2) / 2)

        above = [y for y in h_ys if y < cy - 20]
        below = [y for y in h_ys if y > cy + 20]
        if not above or not below:
            return None
        far_y  = float(np.percentile(above, 15))
        near_y = float(np.percentile(below, 85))
        if near_y - far_y < h * 0.18:
            return None

        # Build pixel→world correspondences
        px_w, wd_w = [], []
        px_w.append([cx, cy]); wd_w.append([52.5, 34.0])  # centre circle

        # Cluster vertical lines
        v_xs_s = sorted(v_xs)
        thr = w * 0.03
        vclusters = []
        for x in v_xs_s:
            if vclusters and abs(x - float(np.median(vclusters[-1]))) < thr:
                vclusters[-1].append(x)
            else:
                vclusters.append([x])
        vx_meds = [float(np.median(c)) for c in vclusters]

        # Match V-line clusters to known world x positions
        N = min(len(vx_meds), 5)
        if N >= 2:
            from itertools import combinations as _comb
            px_arr = np.array(vx_meds[:N])
            best_score = float('inf')
            best_wx = None
            for wx_combo in _comb(PITCH_VX.tolist(), N):
                wx = np.array(wx_combo)
                A = np.vstack([wx, np.ones(N)]).T
                coeffs, _, _, _ = np.linalg.lstsq(A, px_arr, rcond=None)
                a = coeffs[0]
                if a <= 0:
                    continue
                residuals = np.abs(A @ coeffs - px_arr)
                sp = float(np.mean(np.diff(px_arr))) if N > 1 else 1.0
                score = float(np.mean(residuals)) / max(sp, 1.0)
                if score < best_score:
                    best_score = score
                    best_wx = list(wx_combo)
            if best_wx is not None and best_score < 0.08:
                for px_x, wx in zip(vx_meds[:N], best_wx):
                    px_w.append([px_x, far_y]);  wd_w.append([wx,  0.0])
                    px_w.append([px_x, near_y]); wd_w.append([wx, 68.0])

        # Also add top/bottom of centre line from circle
        px_w.append([cx, far_y]);  wd_w.append([52.5,  0.0])
        px_w.append([cx, near_y]); wd_w.append([52.5, 68.0])

        if len(px_w) < 4:
            return None

        H, _ = cv2.findHomography(np.float32(px_w), np.float32(wd_w),
                                  cv2.RANSAC, 3.0)
        if H is None:
            return None

        # Choose outermost V-lines as 4-point reference
        all_vx = sorted(set([cx] + vx_meds))
        left_px = float(all_vx[0])
        right_px = float(all_vx[-1])

        try:
            H_inv = np.linalg.inv(H)
        except np.linalg.LinAlgError:
            return None

        # Get world x for left/right pixel lines
        def _px2wd(px_x, py):
            pt = np.float32([[[px_x, py]]])
            return cv2.perspectiveTransform(pt, H)[0][0]

        left_wx  = float(_px2wd(left_px,  (far_y + near_y) / 2)[0])
        right_wx = float(_px2wd(right_px, (far_y + near_y) / 2)[0])

        # Snap to nearest known world x
        left_wx_snap  = float(PITCH_VX[np.argmin(np.abs(PITCH_VX - left_wx))])
        right_wx_snap = float(PITCH_VX[np.argmin(np.abs(PITCH_VX - right_wx))])

        if left_wx_snap >= right_wx_snap:
            return None

        pixel_pts = np.float32([
            [left_px,  far_y],
            [left_px,  near_y],
            [right_px, far_y],
            [right_px, near_y],
        ])
        real_pts = np.float32([
            [left_wx_snap,  0.0],
            [left_wx_snap, 68.0],
            [right_wx_snap, 0.0],
            [right_wx_snap, 68.0],
        ])

        return pixel_pts, real_pts

    # ── Method 2: Hough line classification ──────────────────────────────────
    @staticmethod
    def _detect_from_lines(frame):
        """
        Detect all visible pitch vertical lines, match them to known world x
        positions (0, 16.5, 52.5, 88.5, 105 m) using a linear fit, and return
        the outermost matched pair as the 4-point reference.
        Returns (pixel_pts 4×2, real_pts 4×2) or None.
        Works for any camera angle.
        """
        lm, _, h, w = _Calibrator._pitch_lines(frame)

        segs = cv2.HoughLinesP(lm, 1, np.pi / 360, threshold=40,
                               minLineLength=max(50, w // 12),
                               maxLineGap=max(15, w // 50))
        if segs is None or len(segs) < 4:
            return None

        h_segs, v_segs = [], []
        for x1, y1, x2, y2 in segs[:, 0]:
            ang = abs(math.degrees(math.atan2(y2 - y1, x2 - x1)))
            if ang < 18 or ang > 162:
                h_segs.append((x1, y1, x2, y2))
            elif 72 < ang < 108:
                if abs(y2 - y1) > h * 0.10:
                    v_segs.append((x1, y1, x2, y2))
        if len(h_segs) < 2 or len(v_segs) < 2:
            return None

        # Far / near touchlines
        h_ys = [(y1+y2)/2 for x1,y1,x2,y2 in h_segs if abs(x2-x1) > w*0.08]
        if len(h_ys) < 2:
            return None
        far_y  = float(np.percentile(h_ys, 15))
        near_y = float(np.percentile(h_ys, 85))
        if near_y - far_y < h * 0.18:
            return None

        # Cluster V-lines by x position
        xs = sorted([(x1+x2)/2 for x1,y1,x2,y2 in v_segs])
        thr = w * 0.025
        clusters = []
        for x in xs:
            if clusters and abs(x - float(np.median(clusters[-1]))) < thr:
                clusters[-1].append(x)
            else:
                clusters.append([x])
        px_xs = [float(np.median(c)) for c in clusters]
        N = min(len(px_xs), 5)
        if N < 2:
            return None

        from itertools import combinations as _comb
        px_arr = np.array(px_xs[:N])

        best_score = float('inf')
        best_wx_combo = None

        for wx_combo in _comb(PITCH_VX.tolist(), N):
            wx = np.array(wx_combo)
            A  = np.vstack([wx, np.ones(N)]).T
            coeffs, _, _, _ = np.linalg.lstsq(A, px_arr, rcond=None)
            a = coeffs[0]
            if a <= 0:
                continue
            if not (w * 0.20 < a * 105 < w * 4.5):
                continue
            residuals = np.abs(A @ coeffs - px_arr)
            sp = float(np.mean(np.diff(px_arr))) if N > 1 else 1.0
            score = float(np.mean(residuals)) / max(sp, 1.0)
            if score < best_score:
                best_score = score
                best_wx_combo = list(wx_combo)

        if best_wx_combo is None or best_score > 0.06:
            return None

        # Use outermost matched lines as reference
        left_px,  left_wx  = px_xs[0],   best_wx_combo[0]
        right_px, right_wx = px_xs[N-1], best_wx_combo[-1]

        if left_wx >= right_wx:
            return None

        # Basic sanity on touchline positions
        if not (h * 0.05 < far_y < h * 0.45):  return None
        if not (h * 0.45 < near_y < h * 0.98): return None

        pixel_pts = np.float32([
            [left_px,  far_y],
            [left_px,  near_y],
            [right_px, far_y],
            [right_px, near_y],
        ])
        real_pts = np.float32([
            [left_wx,  0.0],
            [left_wx, 68.0],
            [right_wx, 0.0],
            [right_wx, 68.0],
        ])

        return pixel_pts, real_pts

    # ── Method 3: rough frame-fraction estimate ───────────────────────────────
    @staticmethod
    def _rough_estimate(frame):
        """
        Last-resort fallback. Tries to detect touchlines first for y accuracy;
        assumes a roughly centred camera showing the full pitch for x.
        Returns (pixel_pts 4×2, real_pts 4×2) — always succeeds.
        """
        h, w = frame.shape[:2]

        # Try to find far/near touchlines from H-lines for better y accuracy
        far_y  = h * 0.25
        near_y = h * 0.75
        try:
            lm, _, _, _ = _Calibrator._pitch_lines(frame)
            segs = cv2.HoughLinesP(lm, 1, np.pi / 360, threshold=30,
                                   minLineLength=max(40, w // 16),
                                   maxLineGap=max(20, w // 40))
            if segs is not None:
                h_ys = [(y1+y2)/2 for x1,y1,x2,y2 in segs[:,0]
                        if abs(math.degrees(math.atan2(y2-y1,x2-x1))) < 20
                        and abs(x2-x1) > w*0.06]
                if len(h_ys) >= 2:
                    fy = float(np.percentile(h_ys, 15))
                    ny = float(np.percentile(h_ys, 85))
                    if ny - fy > h * 0.15:
                        far_y, near_y = fy, ny
        except Exception:
            pass

        # Assume centred camera: left goal at ~5% from left, right at ~95%
        pixel_pts = np.float32([
            [w * 0.05,  far_y],
            [w * 0.05,  near_y],
            [w * 0.95,  far_y],
            [w * 0.95,  near_y],
        ])
        real_pts = np.float32([
            [  0.0,  0.0],
            [  0.0, 68.0],
            [105.0,  0.0],
            [105.0, 68.0],
        ])

        return pixel_pts, real_pts

    # ── Fully automatic public entry point — no user interaction ──────────────
    def run(self, frame):
        """Attempt all auto methods in order; always succeeds."""
        for method, name in [
            (self._detect_from_circle, "center-circle"),
            (self._detect_from_lines,  "Hough-lines"),
        ]:
            result = method(frame)
            if result is not None:
                pixel_pts, real_pts = result
                print(f"Calibration: {name} method succeeded "
                      f"(world x {real_pts[0,0]:.1f}–{real_pts[2,0]:.1f} m visible).")
                self.pixel_pts = pixel_pts
                self.real_pts  = real_pts
                self._save(pixel_pts, real_pts)
                return True

        print("Calibration: auto methods failed — using rough estimate. "
              "LK refinement will correct within ~12 s.")
        pixel_pts, real_pts = self._rough_estimate(frame)
        self.pixel_pts = pixel_pts
        self.real_pts  = real_pts
        # Don't save rough estimate — let LK lock the refined version
        return True

    @staticmethod
    def _save(pixel_pts, real_pts):
        with open(CAL_FILE, 'w') as f:
            json.dump({
                'pixel_pts': np.float32(pixel_pts).tolist(),
                'real_pts':  np.float32(real_pts).tolist(),
            }, f)


# ════════════════════════════════════════════════════════════════════════════
# Continuous live calibration refinement
# ════════════════════════════════════════════════════════════════════════════
class _LiveCalibrator:
    """
    Keeps the homography accurate during the first ~60 s of play using three
    complementary sources every frame:
      1. Lucas-Kanade optical flow  — directly tracks the 4 corner points
      2. Camera-movement fallback   — shifts corners by -cam_mv when LK fails
      3. Auto re-detection          — Hough-line re-run every REDETECT_INTERVAL
                                     frames; blends only if result is close to
                                     the current estimate
    After REFINE_FRAMES frames the transform is locked and saved.
    """
    REDETECT_INTERVAL = 60     # frames between Hough re-detections
    REFINE_FRAMES     = 300    # ~12 s at 25 fps then lock
    LK_ALPHA          = 0.30   # how aggressively tracked pos overrides estimate
    AUTO_ALPHA        = 0.40   # how much a new auto-detect shifts the estimate
    MAX_AUTO_DRIFT    = 0.12   # max mean-distance (fraction of frame width) to trust auto

    def __init__(self, pixel_pts: np.ndarray, real_pts: np.ndarray, frame: np.ndarray):
        self.pts      = np.float32(pixel_pts).reshape(4, 2)
        self.real_pts = np.float32(real_pts).reshape(4, 2)
        self.M        = cv2.getPerspectiveTransform(self.pts, self.real_pts)
        self._n     = 0
        self.locked = False
        self._lk    = dict(winSize=(21, 21), maxLevel=3,
                           criteria=(cv2.TERM_CRITERIA_EPS |
                                     cv2.TERM_CRITERIA_COUNT, 30, 0.01))
        self._prev  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    # ── called every frame ───────────────────────────────────────────────────
    def update(self, frame: np.ndarray, cam_mv: list) -> np.ndarray:
        """Update internal state and return the current 3×3 homography M."""
        if self.locked:
            return self.M
        self._n += 1
        h, w   = frame.shape[:2]
        gray   = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        cam_v  = np.float32(cam_mv)           # (2,) shift to apply when LK fails

        # 1. Lucas-Kanade: track the 4 corners
        src        = self.pts.reshape(-1, 1, 2).astype(np.float32)
        dst, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, gray, src, None,
                                               **self._lk)
        new_pts = self.pts.copy()
        if dst is not None and st is not None:
            good = st.ravel() > 0
            for i in range(4):
                if good[i]:
                    np_ = dst[i].ravel()
                    # Keep update only if the tracked point is still in-frame
                    if 0.01 * w < np_[0] < 0.99 * w and \
                       0.01 * h < np_[1] < 0.99 * h:
                        new_pts[i] = ((1 - self.LK_ALPHA) * self.pts[i]
                                      + self.LK_ALPHA * np_)
                    else:
                        new_pts[i] = self.pts[i] - cam_v   # off-screen: use cam
                else:
                    new_pts[i] = self.pts[i] - cam_v        # lost: use cam
        else:
            new_pts = self.pts - cam_v

        # Clamp to a generous region around the frame (corners may be off-edge)
        new_pts[:, 0] = np.clip(new_pts[:, 0], -w * 0.3, w * 1.3)
        new_pts[:, 1] = np.clip(new_pts[:, 1], -h * 0.3, h * 1.3)
        self.pts = new_pts

        # 2. Periodic Hough re-detection: blend pixel_pts if same real reference
        if self._n % self.REDETECT_INTERVAL == 0:
            result = _Calibrator._detect_from_lines(frame)
            if result is not None:
                auto_px, auto_real = result
                if np.allclose(auto_real, self.real_pts, atol=0.5):
                    drift = float(np.mean(np.linalg.norm(auto_px - self.pts, axis=1)))
                    if drift < w * self.MAX_AUTO_DRIFT:
                        self.pts = ((1 - self.AUTO_ALPHA) * self.pts
                                    + self.AUTO_ALPHA * auto_px)

        # 3. Recompute homography
        try:
            self.M = cv2.getPerspectiveTransform(
                self.pts.astype(np.float32), self.real_pts)
        except Exception:
            pass   # keep previous M on degenerate configs

        # 4. Lock + save after one minute
        if self._n >= self.REFINE_FRAMES:
            self.locked = True
            print("Calibration refinement complete — transform locked.")
            try:
                _Calibrator._save(self.pts, self.real_pts)
                print(f"Refined calibration saved to {CAL_FILE}")
            except Exception:
                pass

        self._prev = gray
        return self.M

    @property
    def status_str(self) -> str:
        if self.locked:
            return "CAL:locked"
        pct = min(99, int(self._n / self.REFINE_FRAMES * 100))
        return f"CAL:{pct}%"


# ════════════════════════════════════════════════════════════════════════════
# Perspective transform + pitch analytics
# ════════════════════════════════════════════════════════════════════════════
class _PitchTransformer:
    GOAL_L = np.array([0.0,    34.0])
    GOAL_R = np.array([105.0,  34.0])

    def __init__(self, pixel_pts: np.ndarray, real_pts: np.ndarray):
        self.M = cv2.getPerspectiveTransform(
            np.float32(pixel_pts), np.float32(real_pts))

    def to_world(self, pixel_point) -> np.ndarray | None:
        pt = np.array([[[float(pixel_point[0]),
                          float(pixel_point[1])]]], dtype=np.float32)
        wp = cv2.perspectiveTransform(pt, self.M)[0][0]
        if -10 <= wp[0] <= PITCH_LEN + 10 and -10 <= wp[1] <= PITCH_WID + 10:
            return wp
        return None

    def player_world(self, players: dict) -> dict:
        out = {}
        for tid, info in players.items():
            fp = get_foot_position(info['bbox'])
            wp = self.to_world(fp)
            if wp is not None:
                out[tid] = wp
        return out

    def ball_world(self, ball_bbox) -> np.ndarray | None:
        if ball_bbox is None:
            return None
        cx = (ball_bbox[0] + ball_bbox[2]) / 2
        cy = (ball_bbox[1] + ball_bbox[3]) / 2
        return self.to_world((cx, cy))

    def danger_score(self, ball_wp, team: int, attack_dir: dict) -> float:
        """0-100: how close the ball is to the team's attacking goal."""
        if ball_wp is None:
            return 0.0
        goal = self.GOAL_R if attack_dir.get(team) == 'right' else self.GOAL_L
        dist = float(measure_distance(ball_wp, goal))
        return max(0.0, 100.0 - dist * (100.0 / 50.0))  # 0 at ≥50 m, 100 at goal

    def pressure(self, holder_tid: int, world_pos: dict,
                 team_map: dict) -> float:
        """0-100: pressure on ball holder from nearby opponents (within 5 m)."""
        if holder_tid not in world_pos:
            return 0.0
        hp   = world_pos[holder_tid]
        ht   = team_map.get(holder_tid, 0)
        opp  = [p for tid, p in world_pos.items()
                if team_map.get(tid, 0) not in (0, ht)]
        if not opp:
            return 0.0
        near = sum(1 for p in opp if measure_distance(hp, p) <= 5)
        return min(100.0, near / 3 * 100.0)

    def zone_attackers(self, world_pos: dict, team_map: dict,
                       team: int, attack_dir: dict) -> int:
        """Count players of team in the attacking third."""
        in_att = 0
        for tid, wp in world_pos.items():
            if team_map.get(tid) != team:
                continue
            x = float(wp[0])
            if attack_dir.get(team) == 'right' and x > 70:
                in_att += 1
            elif attack_dir.get(team) == 'left' and x < 35:
                in_att += 1
        return in_att



# ════════════════════════════════════════════════════════════════════════════
# Camera movement tracker
# ════════════════════════════════════════════════════════════════════════════
class _CameraTracker:
    def __init__(self, first_frame):
        h, w = first_frame.shape[:2]
        self.lk = dict(winSize=(15, 15), maxLevel=2,
                       criteria=(cv2.TERM_CRITERIA_EPS |
                                 cv2.TERM_CRITERIA_COUNT, 10, 0.03))
        mask = np.zeros((h, w), dtype=np.uint8)
        mask[:, :max(1, w // 32)]           = 1
        mask[:, int(w * .70):int(w * .83)]  = 1
        self.fp       = dict(maxCorners=100, qualityLevel=0.3,
                             minDistance=3, blockSize=7, mask=mask)
        self.min_dist  = 5
        self.prev_gray = cv2.cvtColor(first_frame, cv2.COLOR_BGR2GRAY)
        self.prev_feat = cv2.goodFeaturesToTrack(self.prev_gray, **self.fp)
        self.movement  = [0.0, 0.0]

    def update(self, frame):
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mv   = [0.0, 0.0]
        if self.prev_feat is not None and len(self.prev_feat):
            nf, st, _ = cv2.calcOpticalFlowPyrLK(
                self.prev_gray, gray, self.prev_feat, None, **self.lk)
            max_d = 0
            for i, (n, o) in enumerate(zip(nf, self.prev_feat)):
                if not st[i]:
                    continue
                nx, ny = n.ravel(); ox, oy = o.ravel()
                d = math.sqrt((nx-ox)**2 + (ny-oy)**2)
                if d > max_d:
                    max_d = d; mv = [ox-nx, oy-ny]
            if max_d > self.min_dist:
                self.movement = mv
                self.prev_feat = cv2.goodFeaturesToTrack(gray, **self.fp)
            else:
                self.movement = [0.0, 0.0]
        else:
            self.prev_feat = cv2.goodFeaturesToTrack(gray, **self.fp)
        self.prev_gray = gray
        return list(self.movement)


# ════════════════════════════════════════════════════════════════════════════
# Speed / distance tracker
# ════════════════════════════════════════════════════════════════════════════
class _SpeedTracker:
    WINDOW = 5
    SMOOTH = 0.35

    def __init__(self):
        self._pos   : dict = {}
        self._dist  : dict = {}
        self._speed : dict = {}

    def update(self, players, cam_mv, fps, actual_frame,
               world_pos: dict | None = None):
        """Called only on YOLO detection frames."""
        for tid, info in players.items():
            # prefer real-world position if available
            if world_pos and tid in world_pos:
                adj = tuple(world_pos[tid])
                scale = 1.0      # already in metres
            else:
                fp  = get_foot_position(info['bbox'])
                adj = (fp[0] + cam_mv[0], fp[1] + cam_mv[1])
                scale = M_PER_PX

            if tid not in self._pos:
                self._pos[tid]   = deque(maxlen=self.WINDOW + 1)
                self._dist[tid]  = 0.0
                self._speed[tid] = 0.0

            self._pos[tid].append((actual_frame, adj))
            hist = self._pos[tid]
            if len(hist) == self.WINDOW + 1:
                f0, p0 = hist[0]; f1, p1 = hist[-1]
                dt = (f1 - f0) / fps
                if dt > 0:
                    m_dist = measure_distance(p0, p1) * scale
                    raw    = (m_dist / dt) * 3.6
                    self._speed[tid] = (self.SMOOTH * raw
                                        + (1 - self.SMOOTH) * self._speed[tid])
                    self._dist[tid] += m_dist

    def get(self, tid):
        return self._speed.get(tid, 0.0), self._dist.get(tid, 0.0)


# ════════════════════════════════════════════════════════════════════════════
# Game intensity tracker  (per-team tug-of-war)
# ════════════════════════════════════════════════════════════════════════════
class _IntensityTracker:
    """
    Per-team pressing intensity — shown as a tug-of-war bar.

    Each team's intensity is a composite of three signals:
      • Average player speed (km/h)   — faster players = more intensity
      • Ball speed when team has ball — quick passing / driving = intensity
      • Pressing rate (frames in possession / recent window)

    The two raw values are normalised to sum to 100 so they drive the
    split bar directly (Team 1 % vs Team 2 %).
    """
    SMOOTH = 0.06   # EMA: bar moves fluidly, not jumpy

    def __init__(self):
        self._intensity  = {1: 50.0, 2: 50.0}
        self._ball_speeds = {1: deque(maxlen=30), 2: deque(maxlen=30)}
        self._play_speeds = {1: deque(maxlen=30), 2: deque(maxlen=30)}
        self._poss_buf    = {1: deque(maxlen=150), 2: deque(maxlen=150)}

    def update(self, ball_speed_ms: float,
               team_speeds: dict,      # {1: avg_kmh, 2: avg_kmh}
               holder_team: int) -> dict:
        for t in (1, 2):
            spd = team_speeds.get(t, 0.0)
            self._play_speeds[t].append(spd)
            self._poss_buf[t].append(1.0 if holder_team == t else 0.0)
            # ball speed counts when *this* team has the ball
            if holder_team == t:
                self._ball_speeds[t].append(ball_speed_ms)

            play_s = min(100.0, float(np.mean(self._play_speeds[t])) / 28.0 * 100)
            ball_s = min(100.0, float(np.mean(self._ball_speeds[t])) / 25.0 * 100) \
                     if self._ball_speeds[t] else 0.0
            poss_s = min(100.0, float(np.mean(self._poss_buf[t])) * 100.0)

            raw = 0.45 * play_s + 0.30 * ball_s + 0.25 * poss_s
            self._intensity[t] = self.SMOOTH * raw + (1 - self.SMOOTH) * self._intensity[t]

        return dict(self._intensity)   # {1: float, 2: float}


# ════════════════════════════════════════════════════════════════════════════
# Score OCR (background thread)
# ════════════════════════════════════════════════════════════════════════════
class _ScoreReader:
    def __init__(self, enabled=True):
        self.scores    = {1: 0, 2: 0}
        self._goal     = 0
        self._busy     = False
        self._lock     = threading.Lock()
        self._prev_sig = None
        self._reader   = None
        self.ready     = False
        if enabled:
            threading.Thread(target=self._init, daemon=True).start()
        else:
            print("Score OCR disabled.")

    def _init(self):
        try:
            import easyocr
            self._reader = easyocr.Reader(['en'], gpu=False, verbose=False)
            self.ready   = True
            print("Score OCR ready.")
        except Exception as e:
            print(f"easyocr not available ({e}).")

    def tick(self, frame):
        if not self.ready or self._busy:
            return
        x1, y1, x2, y2 = SCORE_ROI
        region = frame[y1:y2, x1:x2]
        sig = region[::4, ::4, 0].tobytes()
        if sig == self._prev_sig:
            return
        self._prev_sig = sig
        self._busy = True
        threading.Thread(target=self._work, args=(region.copy(),),
                         daemon=True).start()

    def _work(self, img):
        try:
            res  = self._reader.readtext(img, detail=0, allowlist='0123456789')
            nums = [int(t) for r in res
                    for t in re.findall(r'\d+', r) if int(t) <= 15]
            if len(nums) >= 2:
                s1, s2 = nums[0], nums[1]
                with self._lock:
                    if s1 > self.scores[1]: self._goal = 1
                    elif s2 > self.scores[2]: self._goal = 2
                    self.scores[1], self.scores[2] = s1, s2
        except Exception:
            pass
        finally:
            self._busy = False

    @property
    def current(self):
        with self._lock:
            return dict(self.scores)

    def pop_goal(self):
        with self._lock:
            g = self._goal; self._goal = 0
        return g


# ════════════════════════════════════════════════════════════════════════════
# Main analyser
# ════════════════════════════════════════════════════════════════════════════
class RealTimeFootballAnalyzer:

    def __init__(self, video_path, model_path='models/best.pt',
                 frame_skip=1, imgsz=320, conf=0.25, delay_ms=1,
                 half=False, ocr=True, headless=False, rtmp_out=None):
        # Auto-detect CUDA device; fall back to CPU
        self._device = '0' if torch.cuda.is_available() else 'cpu'
        self._half   = half and torch.cuda.is_available()
        print(f"Model: {model_path}  device={self._device}  half={self._half}  "
              f"cores={_cores}  imgsz={imgsz}  skip={frame_skip}  delay={delay_ms}ms")

        self.video_path = video_path
        self.headless   = headless
        self.rtmp_out   = rtmp_out
        self._is_live   = video_path.startswith(('rtmp://', 'rtsp://', 'http://', 'https://'))
        self.model      = YOLO(model_path)
        self.tracker    = sv.ByteTrack()
        self.frame_skip = frame_skip
        self.imgsz      = imgsz
        self.conf       = conf
        self.delay_ms   = max(1, delay_ms)
        self._ocr_enabled = ocr

        self.team_assigner  = teamAssigner()
        self.ball_assigner  = PlayerBallAssigner()
        self.score_reader   = _ScoreReader(enabled=ocr)
        self.cam_tracker    = None
        self.speed_tracker  = _SpeedTracker()
        self.pitch          = None   # set after calibration
        self.live_cal       = None   # continuous calibration refiner
        self.calibrator     = _Calibrator()

        self.teams_initialized  = False
        self.player_team_map    : dict[int, int] = {}
        self.attack_dir         = {1: 'right', 2: 'left'}
        self.attack_dir_locked  = False   # set once inferred

        self.team_ball_control  = []
        self.fps_history        = []
        self.likely_smooth      = {1: 50.0, 2: 50.0}
        self.pressure_smooth    = 50.0

        self.intensity_tracker = _IntensityTracker()
        self.goal_flash      = 0
        self.goal_flash_team = 0

        # Goal-injection tug-of-war bars (inertia + goal push)
        self.goal_push    = {1: 0.0, 2: 0.0}
        self.bar_momentum  = 50.0
        self.bar_poss      = 50.0
        self.bar_likely    = 50.0
        self.bar_intensity = 50.0

        self._prev_holder    = -1
        self._prev_ball_wp   = None
        self.last_players    = {}
        self.last_referees   = {}
        self.last_ball_bbox  = None
        self.ball_bbox_hist  = deque(maxlen=30)
        self.cam_movement    = [0.0, 0.0]

    # ── Detection ────────────────────────────────────────────────────────────

    def _detect(self, frame):
        h, w    = frame.shape[:2]
        small   = cv2.resize(frame, (self.imgsz, int(h * self.imgsz / w)))
        res     = self.model.predict(small, imgsz=self.imgsz, conf=self.conf,
                                     verbose=False, half=self._half,
                                     device=self._device)[0]
        names   = res.names
        inv     = {v: k for k, v in names.items()}
        dets    = sv.Detections.from_ultralytics(res)
        sx, sy  = w / small.shape[1], h / small.shape[0]

        for i, cid in enumerate(dets.class_id):
            if names[cid] == 'goalkeeper':
                dets.class_id[i] = inv.get('player', cid)

        tracked = self.tracker.update_with_detections(dets)
        players, referees, ball_bbox = {}, {}, None

        for i in range(len(tracked)):
            x1, y1, x2, y2 = tracked.xyxy[i].tolist()
            bbox = [x1*sx, y1*sy, x2*sx, y2*sy]
            name = names[tracked.class_id[i]]
            tid  = tracked.tracker_id[i]
            if name == 'player':
                players[tid]  = {'bbox': bbox}
            elif name == 'referee':
                referees[tid] = {'bbox': bbox}

        for i in range(len(dets)):
            if names[dets.class_id[i]] == 'ball':
                x1, y1, x2, y2 = dets.xyxy[i].tolist()
                ball_bbox = [x1*sx, y1*sy, x2*sx, y2*sy]
                break

        return players, referees, ball_bbox

    # ── Analytics ────────────────────────────────────────────────────────────

    def _infer_attack_dir(self, world_pos):
        if self.attack_dir_locked or len(world_pos) < 6:
            return
        t1_xs = [float(wp[0]) for tid, wp in world_pos.items()
                 if self.player_team_map.get(tid) == 1]
        t2_xs = [float(wp[0]) for tid, wp in world_pos.items()
                 if self.player_team_map.get(tid) == 2]
        if len(t1_xs) >= 4 and len(t2_xs) >= 4:
            avg1, avg2 = np.mean(t1_xs), np.mean(t2_xs)
            if avg1 < avg2:
                self.attack_dir = {1: 'right', 2: 'left'}
            else:
                self.attack_dir = {1: 'left', 2: 'right'}
            self.attack_dir_locked = True
            print(f"Attack direction inferred: Team1→{self.attack_dir[1]}  "
                  f"Team2→{self.attack_dir[2]}  (press t to flip)")

    def _game_balance(self):
        ctrl = self.team_ball_control
        if not ctrl:
            return {1: 50.0, 2: 50.0}
        def _pct(d):
            if not d: return 50.0, 50.0
            a = np.array(d)
            return float((a==1).mean()*100), float((a==2).mean()*100)
        r1, r2 = _pct(ctrl[-150:])
        o1, o2 = _pct(ctrl)
        b1 = 0.7*r1 + 0.3*o1;  b2 = 0.7*r2 + 0.3*o2
        t = b1 + b2 or 1
        return {1: b1/t*100, 2: b2/t*100}

    def _likely_to_score(self, holder_team, ball_wp, world_pos, pressure):
        ctrl   = self.team_ball_control
        recent = ctrl[-90:] if len(ctrl) >= 90 else ctrl
        m1 = m2 = 0.5
        if recent:
            a = np.array(recent)
            m1, m2 = float((a==1).mean()), float((a==2).mean())

        # danger zone: proximity to attacking goal
        dz1 = self.pitch.danger_score(ball_wp, 1, self.attack_dir) / 100 if self.pitch else 0.0
        dz2 = self.pitch.danger_score(ball_wp, 2, self.attack_dir) / 100 if self.pitch else 0.0

        # attacking zone presence
        if self.pitch and world_pos:
            att1 = self.pitch.zone_attackers(world_pos, self.player_team_map, 1, self.attack_dir)
            att2 = self.pitch.zone_attackers(world_pos, self.player_team_map, 2, self.attack_dir)
            total_players = max(1, len(world_pos))
            az1 = min(1.0, att1 / 5)
            az2 = min(1.0, att2 / 5)
        else:
            az1 = az2 = 0.0

        # holder bonus
        h1 = 1.0 if holder_team == 1 else 0.0
        h2 = 1.0 if holder_team == 2 else 0.0

        # pressure helps attacking team (high pressure on opponent → their threat)
        pr = pressure / 100
        press1 = pr if holder_team == 2 else (1 - pr)  # if opp has ball under pressure
        press2 = pr if holder_team == 1 else (1 - pr)

        prev1 = self.likely_smooth[1] / 100
        prev2 = self.likely_smooth[2] / 100

        raw1 = 0.20*m1 + 0.28*dz1 + 0.20*az1 + 0.12*h1 + 0.10*press1 + 0.10*prev1
        raw2 = 0.20*m2 + 0.28*dz2 + 0.20*az2 + 0.12*h2 + 0.10*press2 + 0.10*prev2
        t    = raw1 + raw2 or 1
        r1, r2 = raw1/t*100, raw2/t*100

        α = 0.15
        s1 = α*r1 + (1-α)*self.likely_smooth[1]
        s2 = α*r2 + (1-α)*self.likely_smooth[2]
        t = s1 + s2 or 1
        self.likely_smooth = {1: s1/t*100, 2: s2/t*100}
        return self.likely_smooth

    # ── Drawing ───────────────────────────────────────────────────────────────

    def _ellipse(self, frame, bbox, color, tid=None):
        x1, y1, x2, y2 = map(int, bbox)
        cx, w = (x1+x2)//2, x2-x1
        cv2.ellipse(frame, (cx, y2), (w//2, int(0.35*w//2)), 0, -45, 235, color, 2)
        if tid is not None:
            rw, rh = 28, 14
            cv2.rectangle(frame, (cx-rw//2, y2+2), (cx+rw//2, y2+rh+2), color, -1)
            cv2.putText(frame, str(tid), (cx-rw//2+3, y2+rh),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0,0,0), 1)

    def _triangle(self, frame, bbox, color):
        x1, y1, x2, _ = map(int, bbox)
        cx  = (x1+x2)//2
        pts = np.array([[cx, y1-18],[cx-7, y1-5],[cx+7, y1-5]], np.int32)
        cv2.fillPoly(frame, [pts.reshape(-1,1,2)], color)
        cv2.polylines(frame, [pts.reshape(-1,1,2)], True, (0,0,0), 1)

    def _speed_label(self, frame, bbox, speed, dist):
        foot = get_foot_position(bbox)
        x, y = int(foot[0]), int(foot[1]) + 15
        cv2.putText(frame, f"~{speed:.0f}km/h", (x-22, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0,0,0), 2)
        cv2.putText(frame, f"{dist:.0f}m", (x-10, y+12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.33, (0,0,0), 2)

    @staticmethod
    def _bar(frame, x, y, w, h, pct_l, col_l, col_r):
        pct_l  = max(0.0, min(100.0, float(pct_l)))
        pct_r  = 100.0 - pct_l
        split  = int(w * pct_l / 100)

        # fill left and right halves
        cv2.rectangle(frame, (x,       y), (x+split, y+h), col_l, -1)
        cv2.rectangle(frame, (x+split, y), (x+w,     y+h), col_r, -1)

        # centre divider line
        if 4 < split < w - 4:
            cv2.line(frame, (x+split, y), (x+split, y+h), (255,255,255), 2)

        # outer border
        cv2.rectangle(frame, (x, y), (x+w, y+h), (60, 60, 60), 1)

        # percentage labels — both sides, larger font
        fs = 0.52
        lbl_l = f"{pct_l:.0f}%"
        lbl_r = f"{pct_r:.0f}%"
        (lw, lh), bl = cv2.getTextSize(lbl_l, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        (rw, _),  _  = cv2.getTextSize(lbl_r, cv2.FONT_HERSHEY_SIMPLEX, fs, 1)
        ty = y + h - 4

        # left label: inside left section if wide enough, else just after split
        lx = x + 6
        if split < lw + 10:
            lx = x + split + 4
        cv2.putText(frame, lbl_l, (lx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255,255,255), 1, cv2.LINE_AA)

        # right label: inside right section if wide enough
        rx = x + w - rw - 6
        if (w - split) < rw + 10:
            rx = x + split - rw - 4
        cv2.putText(frame, lbl_r, (rx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255,255,255), 1, cv2.LINE_AA)

    @staticmethod
    def _intensity_bar(frame, x, y, w, h, pct):
        """Single fill-meter bar for game intensity (0=calm, 100=frantic)."""
        fill = int(w * max(0.0, min(100.0, pct)) / 100)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (40, 40, 40), -1)
        # colour shifts from green → orange → red with intensity
        r = min(255, int(80  + pct * 1.75))
        g = max(0,   int(200 - pct * 2.0))
        cv2.rectangle(frame, (x, y), (x + fill, y + h), (0, g, r), -1)
        cv2.rectangle(frame, (x, y), (x + w, y + h), (80, 80, 80), 1)
        label = f"{pct:.0f}%"
        (lw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.38, 1)
        lx = max(x + 4, min(x + fill - lw - 4, x + w - lw - 4))
        cv2.putText(frame, label, (lx, y + h - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, (255, 255, 255), 1)

    def _draw_minimap(self, frame, players, ball_bbox):
        """Tactical minimap: small pitch with ALL tracked players + ball.
        Uses raw homography on every player pixel pos — no bounds filter."""
        fh, fw = frame.shape[:2]
        mp_w, mp_h = 230, int(230 * 68 / 105)   # ≈ 230 × 149 px
        ox = fw - mp_w - 8                        # top-left x
        oy = TOP_H + 6                            # top-left y

        sx, sy = mp_w / 105.0, mp_h / 68.0

        def w2m(wx, wy):
            px = int(ox + max(0.0, min(PITCH_LEN, float(wx))) * sx)
            py = int(oy + max(0.0, min(PITCH_WID, float(wy))) * sy)
            return px, py

        def px2world(pixel_x, pixel_y):
            """Transform pixel → world metres using raw homography (no filter)."""
            pt = np.array([[[float(pixel_x), float(pixel_y)]]], dtype=np.float32)
            wp = cv2.perspectiveTransform(pt, self.pitch.M)[0][0]
            return float(wp[0]), float(wp[1])

        # semi-transparent dark backing
        ov = frame.copy()
        cv2.rectangle(ov, (ox - 3, oy - 3), (ox + mp_w + 3, oy + mp_h + 3),
                      (15, 15, 15), -1)
        cv2.addWeighted(ov, 0.70, frame, 0.30, 0, frame)

        # pitch surface
        cv2.rectangle(frame, (ox, oy), (ox + mp_w, oy + mp_h), (34, 110, 34), -1)

        # alternating lighter stripes every 10 m
        for band in range(0, 105, 20):
            x1, _ = w2m(band, 0);  x2, _ = w2m(min(band + 10, 105), 0)
            cv2.rectangle(frame, (x1, oy), (x2, oy + mp_h), (40, 120, 40), -1)

        lc = (210, 210, 210)   # line colour

        # pitch outline
        cv2.rectangle(frame, (ox, oy), (ox + mp_w, oy + mp_h), lc, 1)

        # centre line
        cxm = int(ox + 52.5 * sx)
        cv2.line(frame, (cxm, oy), (cxm, oy + mp_h), lc, 1)

        # centre circle  (r = 9.15 m)
        cr = max(1, int(9.15 * sx))
        cc = (cxm, int(oy + 34 * sy))
        cv2.circle(frame, cc, cr, lc, 1)
        cv2.circle(frame, cc, 2, lc, -1)

        # penalty areas  (left + right)
        cv2.rectangle(frame, w2m(0, 13.84),  w2m(16.5, 54.16), lc, 1)
        cv2.rectangle(frame, w2m(88.5, 13.84), w2m(105, 54.16), lc, 1)

        # 6-yard boxes
        cv2.rectangle(frame, w2m(0, 24.84),   w2m(5.5, 43.16),  lc, 1)
        cv2.rectangle(frame, w2m(99.5, 24.84), w2m(105, 43.16), lc, 1)

        # goals (y = 30.34 – 37.66)
        cv2.line(frame, w2m(0,   30.34), w2m(0,   37.66), (0, 200, 255), 3)
        cv2.line(frame, w2m(105, 30.34), w2m(105, 37.66), (0, 200, 255), 3)

        # players — transform ALL via raw homography regardless of pitch bounds
        c1 = tuple(map(int, self.team_assigner.team_colors.get(1, (60,  60, 255))))
        c2 = tuple(map(int, self.team_assigner.team_colors.get(2, (255, 60,  60))))
        for tid, info in players.items():
            fp     = get_foot_position(info['bbox'])
            wx, wy = px2world(fp[0], fp[1])
            team   = self.player_team_map.get(tid, 0)
            col    = c1 if team == 1 else c2 if team == 2 else (190, 190, 190)
            mpx, mpy = w2m(wx, wy)
            cv2.circle(frame, (mpx, mpy), 5, (0, 0, 0), -1)
            cv2.circle(frame, (mpx, mpy), 4, col, -1)

        # ball
        if ball_bbox is not None:
            bcx = (ball_bbox[0] + ball_bbox[2]) / 2
            bcy = (ball_bbox[1] + ball_bbox[3]) / 2
            bwx, bwy = px2world(bcx, bcy)
            bmpx, bmpy = w2m(bwx, bwy)
            cv2.circle(frame, (bmpx, bmpy), 6, (0, 0, 0), -1)
            cv2.circle(frame, (bmpx, bmpy), 5, (255, 255, 255), -1)

        # border
        cv2.rectangle(frame, (ox, oy), (ox + mp_w, oy + mp_h), (80, 80, 80), 1)

    def _draw_hud(self, frame, fps, scores, cam_mv):
        fh, fw = frame.shape[:2]
        c1  = tuple(map(int, self.team_assigner.team_colors.get(1, (60,60,255))))
        c2  = tuple(map(int, self.team_assigner.team_colors.get(2, (255,60,60))))
        pad = 10
        bw  = fw - 2*pad

        # ── top bar ──────────────────────────────────────────────────────────
        ov = frame.copy()
        cv2.rectangle(ov, (0,0), (fw, TOP_H), (20,20,20), -1)
        cv2.addWeighted(ov, ALPHA, frame, 1-ALPHA, 0, frame)

        cv2.putText(frame, f"FPS {fps:.1f}", (8, 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0,220,0), 2)

        # score centre
        s1, s2 = scores[1], scores[2]
        (n1w,_),_ = cv2.getTextSize(str(s1), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
        (dvw,_),_ = cv2.getTextSize("  :  ",  cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
        (n2w,_),_ = cv2.getTextSize(str(s2), cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
        sx = fw//2 - (n1w+dvw+n2w)//2
        cv2.putText(frame, str(s1), (sx, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, c1, 2)
        cv2.putText(frame, "  :  ", (sx+n1w, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (255,255,255), 2)
        cv2.putText(frame, str(s2), (sx+n1w+dvw, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.2, c2, 2)

        cal_str = (self.live_cal.status_str if self.live_cal else "CAL:off")
        info    = f"Cam {cam_mv[0]:+.1f},{cam_mv[1]:+.1f}  {cal_str}"
        cv2.putText(frame, info,
                    (fw-200, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (140,140,140), 1)

        # ── bottom panel (4 bars) ─────────────────────────────────────────
        py  = fh - PANEL_H
        ov3 = frame.copy()
        cv2.rectangle(ov3, (0, py), (fw, fh), (20,20,20), -1)
        cv2.addWeighted(ov3, ALPHA, frame, 1-ALPHA, 0, frame)

        row_h = 44   # title + bar per row

        # team colour legend strip (drawn once above the bars)
        leg_y = py + 2
        cv2.circle(frame, (pad + 6,  leg_y + 6), 5, c1, -1)
        cv2.putText(frame, "TEAM 1", (pad + 14, leg_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, c1, 1)
        cv2.circle(frame, (fw - pad - 50, leg_y + 6), 5, c2, -1)
        cv2.putText(frame, "TEAM 2", (fw - pad - 44, leg_y + 10),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.38, c2, 1)

        def _row(label, y_off, pct):
            ry = py + y_off
            cv2.putText(frame, label, (pad, ry + 13),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.44, (210, 210, 210), 1)
            self._bar(frame, pad, ry + 16, bw, BAR_H, pct, c1, c2)

        _row("MATCH MOMENTUM",  16,             self.bar_momentum)
        _row("BALL POSSESSION", 16 + row_h,     self.bar_poss)
        _row("LIKELY TO SCORE", 16 + 2 * row_h, self.bar_likely)
        _row("GAME INTENSITY",  16 + 3 * row_h, self.bar_intensity)

        # attack direction labels at bottom of panel
        lbl_y = py + 16 + 4 * row_h + 6
        dir1  = f"TEAM 1 ► {self.attack_dir[1].upper()}"
        dir2  = f"TEAM 2 ► {self.attack_dir[2].upper()}"
        cv2.putText(frame, dir1, (pad, lbl_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, c1, 1)
        (tw,_),_ = cv2.getTextSize(dir2, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
        cv2.putText(frame, dir2, (fw - pad - tw, lbl_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.44, c2, 1)

        # ── OCR region indicator (small cyan outline so you can verify placement)
        x1, y1, x2, y2 = SCORE_ROI
        cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 1)

        # ── GOAL! banner ──────────────────────────────────────────────────
        if self.goal_flash > 0:
            self.goal_flash -= 1
            gc  = c1 if self.goal_flash_team == 1 else c2
            txt = f"GOAL!  TEAM {self.goal_flash_team}"
            (gw, gh),_ = cv2.getTextSize(txt, cv2.FONT_HERSHEY_SIMPLEX, 2.0, 4)
            gx, gy = fw//2 - gw//2, fh//2 + gh//2
            cv2.putText(frame, txt, (gx+3, gy+3), cv2.FONT_HERSHEY_SIMPLEX, 2.0, (0,0,0), 6)
            cv2.putText(frame, txt, (gx, gy),     cv2.FONT_HERSHEY_SIMPLEX, 2.0, gc,      4)

    # ── Main loop ─────────────────────────────────────────────────────────────

    def run(self):
        cap = cv2.VideoCapture(self.video_path)
        if not cap.isOpened():
            print(f"Cannot open '{self.video_path}'"); return

        fps_src = cap.get(cv2.CAP_PROP_FPS) or 25
        print(f"Video FPS: {fps_src:.1f}   q=quit  t=flip-attack  r=recalibrate")

        # read first frame for calibration
        ret, first = cap.read()
        if not ret:
            print("Cannot read first frame"); return
        if not self._is_live:
            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

        # set up ffmpeg RTMP output if requested
        _ffmpeg_proc = None
        if self.rtmp_out:
            h_f, w_f = first.shape[:2]
            _ffmpeg_proc = subprocess.Popen([
                'ffmpeg', '-y',
                '-f', 'rawvideo', '-vcodec', 'rawvideo',
                '-pix_fmt', 'bgr24',
                '-s', f'{w_f}x{h_f}',
                '-r', str(int(fps_src)),
                '-i', '-',
                '-c:v', 'libx264', '-pix_fmt', 'yuv420p',
                '-preset', 'ultrafast', '-tune', 'zerolatency',
                '-f', 'flv', self.rtmp_out
            ], stdin=subprocess.PIPE)
            print(f"Streaming output → {self.rtmp_out}")

        self.cam_tracker = _CameraTracker(first)

        # calibration — fully automatic, no user input needed
        if not self.calibrator.load():
            print("Running auto-calibration (center-circle → Hough-lines → rough estimate)…")
            self.calibrator.run(first)

        self.pitch    = _PitchTransformer(self.calibrator.pixel_pts,
                                          self.calibrator.real_pts)
        self.live_cal = _LiveCalibrator(self.calibrator.pixel_pts,
                                        self.calibrator.real_pts, first)
        print(f"Pitch transform active. LK refinement runs for "
              f"{_LiveCalibrator.REFINE_FRAMES} frames (~12 s) then locks.")

        frame_count      = 0
        ball_interpolated = False

        while True:
            t0          = time.time()
            ret, frame  = cap.read()
            if not ret:
                if self._is_live:
                    continue   # live stream: lost frame, keep waiting
                cap.set(cv2.CAP_PROP_POS_FRAMES, 0); continue

            frame_count += 1

            # camera movement
            self.cam_movement = self.cam_tracker.update(frame)

            # live calibration refinement (every frame, very cheap)
            if self.live_cal is not None:
                self.pitch.M = self.live_cal.update(frame, self.cam_movement)

            # score OCR
            self.score_reader.tick(frame)
            gt = self.score_reader.pop_goal()
            if gt:
                self.goal_flash = GOAL_DUR; self.goal_flash_team = gt
                self.goal_push[gt] = 40.0   # inject strong push to bars
                print(f"GOAL! Team {gt}  {self.score_reader.current}")
            scores = self.score_reader.current

            # ── YOLO every N frames ───────────────────────────────────────
            ball_interpolated = False
            if frame_count % self.frame_skip == 0:
                players, referees, ball_bbox = self._detect(frame)

                if not self.teams_initialized and len(players) >= 4:
                    try:
                        self.team_assigner.assign_team_color(frame, players)
                        self.teams_initialized = True
                        print("Teams initialised.")
                    except Exception:
                        pass

                self.last_players  = players
                self.last_referees = referees

                if ball_bbox:
                    self.ball_bbox_hist.append(ball_bbox)
                    self.last_ball_bbox = ball_bbox
                elif self.ball_bbox_hist:
                    self.last_ball_bbox  = self.ball_bbox_hist[-1]
                    ball_interpolated    = True
                else:
                    self.last_ball_bbox  = None

                # world positions
                world_pos = (self.pitch.player_world(players)
                             if self.pitch else {})
                ball_wp   = (self.pitch.ball_world(self.last_ball_bbox)
                             if self.pitch else None)

                # update team map
                if self.teams_initialized:
                    for tid, info in players.items():
                        t = self.team_assigner.get_player_team(
                            frame, info['bbox'], tid)
                        self.player_team_map[tid] = t

                # infer attack direction once
                if self.pitch:
                    self._infer_attack_dir(world_pos)

                # speed
                self.speed_tracker.update(
                    players, self.cam_movement, fps_src,
                    frame_count, world_pos if self.pitch else None)

                # ball speed (m/s) for intensity — only on detection frames
                if self.pitch and ball_wp is not None and self._prev_ball_wp is not None:
                    dt_det = self.frame_skip / fps_src
                    self._ball_speed_ms = float(
                        measure_distance(ball_wp, self._prev_ball_wp) / max(dt_det, 0.01))
                else:
                    self._ball_speed_ms = getattr(self, '_ball_speed_ms', 0.0)
                self._prev_ball_wp = ball_wp

                # store for between-detection frames
                self._world_pos = world_pos
                self._ball_wp   = ball_wp
            else:
                world_pos = getattr(self, '_world_pos', {})
                ball_wp   = getattr(self, '_ball_wp',   None)

            players   = self.last_players
            referees  = self.last_referees
            ball_bbox = self.last_ball_bbox

            # ── Possession ───────────────────────────────────────────────
            holder      = -1
            holder_team = 0
            if ball_bbox and players:
                holder = self.ball_assigner.assign_ball_to_player(players, ball_bbox)
            if holder != -1 and self.teams_initialized:
                holder_team = self.team_assigner.get_player_team(
                    frame, players[holder]['bbox'], holder)

            if holder_team in (1, 2):
                self.team_ball_control.append(holder_team)
            elif self.team_ball_control:
                self.team_ball_control.append(self.team_ball_control[-1])

            # pressure
            pressure = 0.0
            if self.pitch and world_pos:
                pressure = self.pitch.pressure(holder, world_pos, self.player_team_map)
            self.pressure_smooth = 0.2*pressure + 0.8*self.pressure_smooth

            # ── Analytics ─────────────────────────────────────────────────
            balance = self._game_balance()
            likely  = self._likely_to_score(holder_team, ball_wp,
                                             world_pos, self.pressure_smooth)

            # per-team average speeds for intensity tracker
            team_speeds = {1: 0.0, 2: 0.0}
            for t in (1, 2):
                spds = [self.speed_tracker.get(tid)[0]
                        for tid, info in players.items()
                        if self.player_team_map.get(tid) == t]
                if spds:
                    team_speeds[t] = float(np.mean(spds))

            holder_changed = (holder != -1 and holder != self._prev_holder
                              and self._prev_holder != -1)
            self._prev_holder = holder
            ball_spd_ms = getattr(self, '_ball_speed_ms', 0.0)
            intensity_raw = self.intensity_tracker.update(
                ball_spd_ms, team_speeds, holder_team)

            # ── Tug-of-war bar updates (inertia + goal push) ──────────────
            self.goal_push[1] *= 0.992
            self.goal_push[2] *= 0.992
            push = self.goal_push[1] - self.goal_push[2]

            def _ib(cur, raw):
                target = max(0.0, min(100.0, raw + push))
                return 0.96 * cur + 0.04 * target

            poss_raw = (float((np.array(self.team_ball_control) == 1).mean() * 100)
                        if self.team_ball_control else 50.0)
            t_sum = intensity_raw[1] + intensity_raw[2] or 1.0
            int_raw = intensity_raw[1] / t_sum * 100.0
            self.bar_momentum  = _ib(self.bar_momentum,  balance[1])
            self.bar_poss      = _ib(self.bar_poss,      poss_raw)
            self.bar_likely    = _ib(self.bar_likely,    likely[1])
            self.bar_intensity = _ib(self.bar_intensity, int_raw)

            # ── Draw players ──────────────────────────────────────────────
            for tid, info in players.items():
                color = (200, 200, 200)
                if self.teams_initialized:
                    team  = self.team_assigner.get_player_team(
                        frame, info['bbox'], tid)
                    color = tuple(map(int,
                        self.team_assigner.team_colors.get(team, (200,200,200))))
                self._ellipse(frame, info['bbox'], color, tid)
                if tid == holder:
                    self._triangle(frame, info['bbox'], (0,0,220))
                spd, dst = self.speed_tracker.get(tid)
                if spd > 0.5:
                    self._speed_label(frame, info['bbox'], spd, dst)

            for _, info in referees.items():
                self._ellipse(frame, info['bbox'], (0,220,220))

            if ball_bbox:
                bcol = (160,160,160) if ball_interpolated else (0,220,0)
                self._triangle(frame, ball_bbox, bcol)

            # ── FPS + HUD ─────────────────────────────────────────────────
            elapsed = time.time() - t0
            self.fps_history.append(1/elapsed if elapsed > 0 else 0)
            if len(self.fps_history) > 30: self.fps_history.pop(0)

            self._draw_hud(frame, float(np.mean(self.fps_history)),
                           scores, self.cam_movement)

            # minimap overlay (only when pitch is calibrated)
            if self.pitch:
                self._draw_minimap(frame, players, ball_bbox)

            if frame_count % 50 == 0: gc.collect()

            if self.headless or _ffmpeg_proc:
                if _ffmpeg_proc:
                    try:
                        _ffmpeg_proc.stdin.write(frame.tobytes())
                    except BrokenPipeError:
                        print("ffmpeg pipe closed"); break
                if frame_count % 100 == 0:
                    fps_now = float(np.mean(self.fps_history)) if self.fps_history else 0
                    s = self.score_reader.current
                    print(f"[{frame_count}] FPS={fps_now:.1f}  Score: {s[1]}-{s[2]}")
            else:
                cv2.imshow('Football Analysis  [q=quit  t=flip  r=recal]', frame)
                key = cv2.waitKey(self.delay_ms) & 0xFF
                if key == ord('q'):
                    break
                elif key == ord('t'):
                    self.attack_dir = {1: self.attack_dir[2], 2: self.attack_dir[1]}
                    self.attack_dir_locked = True
                    print(f"Attack direction flipped: T1→{self.attack_dir[1]}  T2→{self.attack_dir[2]}")
                elif key == ord('r'):
                    if os.path.exists(CAL_FILE): os.remove(CAL_FILE)
                    print("Calibration deleted — re-calibrate on next run")

        cap.release()
        if _ffmpeg_proc:
            _ffmpeg_proc.stdin.close()
            _ffmpeg_proc.wait()
        if not self.headless and not _ffmpeg_proc:
            cv2.destroyAllWindows()
        s = self.score_reader.current
        print(f"\nFinal: Team1 {s[1]} - {s[2]} Team2")


# ════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    import argparse
    ap = argparse.ArgumentParser(description='Real-time football analyser')
    ap.add_argument('video',               help='Video file path or stream URL (rtmp://, rtsp://, http://)')
    ap.add_argument('--skip',    type=int, default=1,     help='Detect every Nth frame (default 1)')
    ap.add_argument('--imgsz',   type=int, default=320,   help='YOLO input size px (default 320)')
    ap.add_argument('--delay',   type=int, default=1,     help='Min ms between frames (default 1)')
    ap.add_argument('--model',   default='models/best.pt',help='YOLO model path (.pt or .engine)')
    ap.add_argument('--half',    action='store_true',     help='FP16 inference (GPU only)')
    ap.add_argument('--no-ocr',  action='store_true',     help='Disable score OCR (saves ~500 MB RAM)')
    ap.add_argument('--headless',action='store_true',     help='No display window — for headless servers')
    ap.add_argument('--rtmp-out',default=None,            help='Push annotated stream to this RTMP URL')
    args = ap.parse_args()

    RealTimeFootballAnalyzer(
        video_path = args.video,
        model_path = args.model,
        frame_skip = args.skip,
        imgsz      = args.imgsz,
        delay_ms   = args.delay,
        half       = args.half,
        ocr        = not args.no_ocr,
        headless   = args.headless,
        rtmp_out   = args.rtmp_out,
    ).run()
