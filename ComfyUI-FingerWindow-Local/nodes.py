"""ComfyUI-FingerWindow

Two-hand finger-frame gesture -> the quad the fingers form becomes a window
into an AI-restyled / character-swapped version of the SAME footage.

The tracker is a port of the audited pipeline in
sophiamyang/finger-frame-effect-ai composite.py (anatomical corner ordering,
spread/area gates with hysteresis, teleport rejection, velocity-adaptive
smoothing, dropout hold, presence fade).

The compositing is a SCREEN-ALIGNED reveal: the generated frames must be
pixel-aligned with the driving frames, and the window simply un-hides them.
It is NOT a homography warp of separately generated content into the quad.
"""

import math
import os

import cv2
import numpy as np
import torch

import mediapipe as mp
from mediapipe.tasks.python import BaseOptions
from mediapipe.tasks.python.vision import (
    HandLandmarker, HandLandmarkerOptions, RunningMode,
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_MODEL_PATH = os.path.join(_HERE, "models", "hand_landmarker.task")
_FACE_MODEL_PATH = os.path.join(_HERE, "models", "blaze_face_short_range.tflite")

_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/hand_landmarker/"
              "hand_landmarker/float16/1/hand_landmarker.task")
_FACE_MODEL_URL = ("https://storage.googleapis.com/mediapipe-models/face_detector/"
                   "blaze_face_short_range/float16/1/blaze_face_short_range.tflite")

WRIST, THUMB_TIP, INDEX_TIP, MIDDLE_MCP = 0, 4, 8, 9

# BlazeFace keypoint order for the reference-crop helper.
EYE_L, EYE_R = 0, 1


# --------------------------------------------------------------------------
# tensor helpers
# --------------------------------------------------------------------------

def _tensor_batch_to_bgr_list(t):
    arr = (t.detach().cpu().numpy()[..., :3] * 255.0).clip(0, 255).astype(np.uint8)
    return [cv2.cvtColor(f, cv2.COLOR_RGB2BGR) for f in arr]


def _bgr_list_to_tensor_batch(frames):
    out = np.stack([cv2.cvtColor(f, cv2.COLOR_BGR2RGB) for f in frames], axis=0)
    return torch.from_numpy(out.astype(np.float32) / 255.0)


# --------------------------------------------------------------------------
# geometry helpers
# --------------------------------------------------------------------------

def _dist(a, b):
    return math.hypot(a[0] - b[0], a[1] - b[1])


def _lerp_pt(a, b, t):
    return (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)


def _polygon_area(pts):
    a = 0.0
    for i in range(len(pts)):
        p, q = pts[i], pts[(i + 1) % len(pts)]
        a += p[0] * q[1] - q[0] * p[1]
    return abs(a / 2.0)


def _angle_sorted(pts):
    cx = sum(p[0] for p in pts) / len(pts)
    cy = sum(p[1] for p in pts) / len(pts)
    return sorted(pts, key=lambda p: math.atan2(p[1] - cy, p[0] - cx))


def _quad_axes(quad):
    """quad is [TL, TR, BR, BL] in the anatomical order
    [A.index, B.index, B.thumb, A.thumb]. Returns centroid, unit u, unit v,
    half width, half height -- rotation-aware."""
    p = np.asarray(quad, dtype=np.float32)
    c = p.mean(axis=0)
    u = ((p[1] - p[0]) + (p[2] - p[3])) * 0.5
    v = ((p[3] - p[0]) + (p[2] - p[1])) * 0.5
    lu = float(np.linalg.norm(u))
    lv = float(np.linalg.norm(v))
    if lu < 1e-3:
        u, lu = np.array([1.0, 0.0], np.float32), 1.0
    else:
        u = u / lu
    if lv < 1e-3:
        v, lv = np.array([0.0, 1.0], np.float32), 1.0
    else:
        v = v / lv
    return c, u, v, max(lu * 0.5, 1.0), max(lv * 0.5, 1.0)


# --------------------------------------------------------------------------
# tracker (port of the reference implementation)
# --------------------------------------------------------------------------

class _FrameTracker:
    def __init__(self, width, height, max_lost_frames=25, jump_confirm_frames=2,
                 jump_fraction=0.3, alpha_min=0.35, alpha_max=0.85,
                 alpha_scale=0.05, presence_in=0.12, presence_out=0.05,
                 spread_acquire=0.75, spread_keep=0.2,
                 area_acquire=0.005, area_keep=0.0005):
        self.w, self.h = width, height
        self.max_lost = max_lost_frames
        self.jump_confirm = jump_confirm_frames
        self.jump_fraction = jump_fraction
        self.alpha_min, self.alpha_max = alpha_min, alpha_max
        self.alpha_scale = alpha_scale
        self.presence_in, self.presence_out = presence_in, presence_out
        self.spread_acquire, self.spread_keep = spread_acquire, spread_keep
        self.area_acquire, self.area_keep = area_acquire, area_keep

        self.corners = None
        self.presence = 0.0
        self.frame_active = False
        self.lost_frames = 0
        self.jump_frames = 0

    def compute_quad(self, hands):
        if len(hands) != 2:
            return None
        info = []
        for lm in hands:
            def px(i):
                return (lm[i].x * self.w, lm[i].y * self.h)
            index, thumb = px(INDEX_TIP), px(THUMB_TIP)
            scale = _dist(px(WRIST), px(MIDDLE_MCP)) + 1.0
            needed = self.spread_keep if self.frame_active else self.spread_acquire
            if _dist(thumb, index) < scale * needed:
                return None
            info.append({"index": index, "thumb": thumb, "wx": px(WRIST)[0]})
        info.sort(key=lambda hd: hd["wx"])
        a, b = info
        pts = [a["index"], b["index"], b["thumb"], a["thumb"]]
        min_area = self.area_keep if self.frame_active else self.area_acquire
        if _polygon_area(_angle_sorted(pts)) < self.w * self.h * min_area:
            return None
        return pts

    def update(self, hands):
        target = self.compute_quad(hands) if hands else None
        if target:
            if self.corners is None:
                self.lost_frames = 0
                self.frame_active = True
                self.jump_frames = 0
                self.corners = target
                self.presence = min(1.0, self.presence + self.presence_in)
            else:
                moved = sum(_dist(p, c) for p, c in zip(target, self.corners)) / 4.0
                if (moved > self.w * self.jump_fraction
                        and self.jump_frames + 1 < self.jump_confirm):
                    self.jump_frames += 1
                    self.lost_frames += 1
                    if self.lost_frames > self.max_lost:
                        self.presence = max(0.0, self.presence - self.presence_out)
                else:
                    self.lost_frames = 0
                    self.frame_active = True
                    self.jump_frames = 0
                    alpha = min(self.alpha_max,
                                max(self.alpha_min,
                                    moved / (self.w * self.alpha_scale)))
                    self.corners = [_lerp_pt(c, p, alpha)
                                    for c, p in zip(self.corners, target)]
                    self.presence = min(1.0, self.presence + self.presence_in)
        elif self.corners is not None and self.lost_frames < self.max_lost:
            self.lost_frames += 1
            self.presence = min(1.0, self.presence + self.presence_in)
        else:
            self.presence = max(0.0, self.presence - self.presence_out)
            if self.presence == 0:
                self.corners = None
                self.frame_active = False
                self.jump_frames = 0
        if self.presence > 0.01 and self.corners is not None:
            return list(self.corners), float(self.presence)
        return None, float(self.presence)


def _ensure_file(path, url, label):
    if os.path.isfile(path) and os.path.getsize(path) > 10000:
        return True
    import urllib.request
    tmp = path + ".part"
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        print(f"[FingerWindow] downloading {label} -> {path}")
        req = urllib.request.Request(url, headers={"User-Agent": "ComfyUI-FingerWindow"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            f.write(r.read())
        if os.path.getsize(tmp) < 10000:
            raise IOError("downloaded file is too small")
        os.replace(tmp, path)
        return True
    except Exception as e:
        print(f"[FingerWindow] download of {label} failed ({e}). Fetch manually:\n"
              f"  curl -L -o \"{path}\" {url}")
        try:
            os.remove(tmp)
        except OSError:
            pass
        return False


# --------------------------------------------------------------------------
# nodes
# --------------------------------------------------------------------------

class FingerWindowTrack:
    """Tracks the two-hand finger-frame quad across the driving video."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Driving video frames with the gesture"}),
            },
            "optional": {
                "detection_confidence": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 1.0, "step": 0.05}),
                "tracking_confidence": ("FLOAT", {"default": 0.3, "min": 0.05, "max": 1.0, "step": 0.05}),
                "max_lost_frames": ("INT", {"default": 25, "min": 0, "max": 240, "step": 1,
                    "tooltip": "How long the window is held through a detection dropout"}),
                "smoothing_min": ("FLOAT", {"default": 0.35, "min": 0.01, "max": 1.0, "step": 0.01,
                    "tooltip": "Lerp factor when the hands are still (lower = smoother)"}),
                "smoothing_max": ("FLOAT", {"default": 0.85, "min": 0.01, "max": 1.0, "step": 0.01,
                    "tooltip": "Lerp factor when the hands move fast (higher = less lag)"}),
                "spread_acquire": ("FLOAT", {"default": 0.75, "min": 0.05, "max": 3.0, "step": 0.05,
                    "tooltip": "Thumb-index spread needed to START the window, in palm units"}),
                "spread_keep": ("FLOAT", {"default": 0.2, "min": 0.01, "max": 3.0, "step": 0.01,
                    "tooltip": "Spread needed to KEEP it. Lower = you can pinch it nearly shut."}),
                "area_acquire": ("FLOAT", {"default": 0.005, "min": 0.0, "max": 0.5, "step": 0.001}),
                "area_keep": ("FLOAT", {"default": 0.0005, "min": 0.0, "max": 0.5, "step": 0.0001}),
                "presence_in": ("FLOAT", {"default": 0.12, "min": 0.01, "max": 1.0, "step": 0.01}),
                "presence_out": ("FLOAT", {"default": 0.05, "min": 0.01, "max": 1.0, "step": 0.01}),
            },
        }

    RETURN_TYPES = ("FINGERWINDOW_TRACK", "INT", "STRING")
    RETURN_NAMES = ("track", "detected", "info")
    FUNCTION = "run"
    CATEGORY = "FingerWindow"
    DESCRIPTION = "MediaPipe two-hand finger-frame tracking with hysteresis, teleport rejection and presence fade."

    def run(self, images, detection_confidence=0.3, tracking_confidence=0.3,
            max_lost_frames=25, smoothing_min=0.35, smoothing_max=0.85,
            spread_acquire=0.75, spread_keep=0.2, area_acquire=0.005,
            area_keep=0.0005, presence_in=0.12, presence_out=0.05):

        if not _ensure_file(_MODEL_PATH, _MODEL_URL, "hand_landmarker.task"):
            raise FileNotFoundError(f"hand_landmarker.task missing at {_MODEL_PATH}")

        frames = _tensor_batch_to_bgr_list(images)
        h, w = frames[0].shape[:2]

        landmarker = HandLandmarker.create_from_options(HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=_MODEL_PATH),
            running_mode=RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        ))

        tracker = _FrameTracker(w, h, max_lost_frames=max_lost_frames,
                                alpha_min=smoothing_min, alpha_max=smoothing_max,
                                presence_in=presence_in, presence_out=presence_out,
                                spread_acquire=spread_acquire, spread_keep=spread_keep,
                                area_acquire=area_acquire, area_keep=area_keep)

        quads, presences = [], []
        try:
            for i, frame in enumerate(frames):
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                res = landmarker.detect_for_video(
                    mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb),
                    int(i * 1000 / 30.0),
                )
                quad, presence = tracker.update(res.hand_landmarks or [])
                quads.append(None if quad is None
                             else np.asarray(quad, dtype=np.float32))
                presences.append(presence)
        finally:
            landmarker.close()

        detected = sum(1 for q in quads if q is not None)
        info = f"frames={len(frames)} window_visible={detected} src={w}x{h}"
        print(f"[FingerWindowTrack] {info}")

        track = {"quads": quads, "presence": presences, "src_size": (w, h)}
        return (track, detected, info)


class FingerWindowRegion:
    """Picks the rectangle of the driving frame that actually has to be
    generated: the union of every tracked window plus (optionally) the head,
    so the generator never wastes pixels on parts nobody will ever see."""

    MODES = ["union_quads", "union_quads_plus_face", "full_frame"]

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "Driving video frames (full resolution)"}),
                "track": ("FINGERWINDOW_TRACK",),
            },
            "optional": {
                "mode": (cls.MODES, {"default": "union_quads_plus_face",
                    "tooltip": "union_quads = only what the window ever shows. "
                               "plus_face = also include the head so the swap model has context. "
                               "full_frame = no crop, faithful to the original effect."}),
                "pad": ("FLOAT", {"default": 0.15, "min": 0.0, "max": 2.0, "step": 0.01,
                    "tooltip": "Extra margin around the region, as a fraction of its size"}),
                "target_pixels": ("INT", {"default": 399360, "min": 65536, "max": 4194304, "step": 4096,
                    "tooltip": "Generation budget in pixels. 399360 = 832x480."}),
                "max_upscale": ("FLOAT", {"default": 1.5, "min": 0.25, "max": 4.0, "step": 0.05,
                    "tooltip": "Cap on scaling the crop UP to reach target_pixels"}),
                "snap": ("INT", {"default": 32, "min": 8, "max": 64, "step": 8,
                    "tooltip": "Round the output resolution to a multiple of this (SCAIL-2 wants 32)"}),
                "max_aspect": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 8.0, "step": 0.1,
                    "tooltip": "Stop the crop becoming a ribbon: the short side is grown until "
                               "the aspect is within this. Video models hate extreme aspects."}),
                "face_samples": ("INT", {"default": 12, "min": 1, "max": 200, "step": 1,
                    "tooltip": "How many frames to probe for the head bbox"}),
            },
        }

    RETURN_TYPES = ("IMAGE", "FINGERWINDOW_REGION", "INT", "INT", "STRING")
    RETURN_NAMES = ("images", "region", "width", "height", "info")
    FUNCTION = "run"
    CATEGORY = "FingerWindow"
    DESCRIPTION = ("Crops the driving video to the region the window can ever reveal "
                   "and resizes it to the generation budget. The crop transform is "
                   "carried in `region` so the result pastes back pixel-exact.")

    def run(self, images, track, mode="union_quads_plus_face", pad=0.15,
            target_pixels=399360, max_upscale=1.5, snap=32, max_aspect=2.0,
            face_samples=12):

        frames = _tensor_batch_to_bgr_list(images)
        h, w = frames[0].shape[:2]
        quads = track["quads"]

        if mode == "full_frame":
            x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)
            note = "full frame"
        else:
            xs0, ys0, xs1, ys1 = [], [], [], []
            for q in quads:
                if q is None:
                    continue
                xs0.append(q[:, 0].min()); xs1.append(q[:, 0].max())
                ys0.append(q[:, 1].min()); ys1.append(q[:, 1].max())
            if not xs0:
                x0, y0, x1, y1 = 0.0, 0.0, float(w), float(h)
                note = "NO WINDOW TRACKED - fell back to full frame"
            else:
                x0, y0 = float(min(xs0)), float(min(ys0))
                x1, y1 = float(max(xs1)), float(max(ys1))
                note = "union of tracked windows"

            if mode == "union_quads_plus_face":
                fb = self._face_union(frames, face_samples)
                if fb is not None:
                    fx0, fy0, fx1, fy1 = fb
                    x0, y0 = min(x0, fx0), min(y0, fy0)
                    x1, y1 = max(x1, fx1), max(y1, fy1)
                    note += " + head"
                else:
                    note += " (no face found)"

        rw, rh = x1 - x0, y1 - y0
        x0 -= rw * pad; x1 += rw * pad
        y0 -= rh * pad; y1 += rh * pad

        # keep the crop out of ribbon territory
        rw, rh = x1 - x0, y1 - y0
        if max_aspect >= 1.0 and rw > 0 and rh > 0:
            if rw / rh > max_aspect:
                need = rw / max_aspect
                cy = (y0 + y1) * 0.5
                y0, y1 = cy - need * 0.5, cy + need * 0.5
            elif rh / rw > max_aspect:
                need = rh / max_aspect
                cx = (x0 + x1) * 0.5
                x0, x1 = cx - need * 0.5, cx + need * 0.5

        x0 = int(max(0, math.floor(x0))); y0 = int(max(0, math.floor(y0)))
        x1 = int(min(w, math.ceil(x1))); y1 = int(min(h, math.ceil(y1)))
        rw, rh = max(8, x1 - x0), max(8, y1 - y0)

        scale = min(math.sqrt(float(target_pixels) / float(rw * rh)),
                    float(max_upscale))
        floor_wh = snap * 4
        base_w = max(floor_wh, int(round(rw * scale / snap)) * snap)
        base_h = max(floor_wh, int(round(rh * scale / snap)) * snap)
        # pick the snapped pair whose aspect is closest to the crop's
        want = rw / float(rh)
        best = None
        for cw in {max(floor_wh, base_w - snap), base_w, base_w + snap}:
            for ch in {max(floor_wh, base_h - snap), base_h, base_h + snap}:
                if cw * ch > target_pixels * 1.12:
                    continue
                err = abs(math.log((cw / float(ch)) / want))
                if best is None or err < best[0]:
                    best = (err, cw, ch)
        out_w, out_h = (base_w, base_h) if best is None else (best[1], best[2])

        interp = cv2.INTER_AREA if out_w < rw else cv2.INTER_LANCZOS4
        crops = [cv2.resize(f[y0:y1, x0:x1], (out_w, out_h), interpolation=interp)
                 for f in frames]

        region = {"rect": (x0, y0, rw, rh), "gen_size": (out_w, out_h),
                  "src_size": (w, h), "mode": mode}
        info = (f"{note}: rect=({x0},{y0},{rw}x{rh}) of {w}x{h} -> gen {out_w}x{out_h} "
                f"({100.0 * out_w * out_h / (w * h):.0f}% of a full-frame render)")
        print(f"[FingerWindowRegion] {info}")
        return (_bgr_list_to_tensor_batch(crops), region, out_w, out_h, info)

    @staticmethod
    def _face_union(frames, samples):
        idx = np.unique(np.linspace(0, len(frames) - 1, max(1, samples)).astype(int))
        box = None
        for i in idx:
            found, _ = _detect_face(frames[int(i)], 0.4)
            if found is None:
                continue
            fx, fy, fw, fh, _ = found
            b = (fx, fy, fx + fw, fy + fh)
            box = b if box is None else (min(box[0], b[0]), min(box[1], b[1]),
                                         max(box[2], b[2]), max(box[3], b[3]))
        return box


def _median_filter(v, win):
    if win < 3 or len(v) < 3:
        return v.copy()
    win = win if win % 2 == 1 else win + 1
    r = win // 2
    pad = np.pad(v, (r, r), mode="edge")
    return np.array([np.median(pad[i:i + win]) for i in range(len(v))], np.float64)


def _box_filter(v, win):
    if win < 3 or len(v) < 3:
        return v.copy()
    win = win if win % 2 == 1 else win + 1
    r = win // 2
    pad = np.pad(v, (r, r), mode="edge")
    k = np.ones(win) / win
    return np.convolve(pad, k, mode="valid")


def _fill_and_smooth(vals, valid, med=9, box=15):
    """vals: (N, C) float, valid: (N,) bool -> gaps interpolated, then smoothed."""
    idx = np.flatnonzero(valid)
    out = np.array(vals, dtype=np.float64, copy=True)
    all_i = np.arange(len(out))
    for c in range(out.shape[1]):
        out[:, c] = np.interp(all_i, idx, out[idx, c])
        out[:, c] = _box_filter(_median_filter(out[:, c], med), box)
    return out


class _FaceDetector:
    """Persistent BlazeFace. Returns the eye-line: (cx, cy, eye_distance)."""

    def __init__(self, confidence=0.25):
        self.det = None
        if _ensure_face_model():
            try:
                from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
                self.det = FaceDetector.create_from_options(FaceDetectorOptions(
                    base_options=BaseOptions(model_asset_path=_FACE_MODEL_PATH),
                    running_mode=RunningMode.IMAGE,
                    min_detection_confidence=confidence,
                ))
            except Exception as e:
                print(f"[FingerWindow] face detector unavailable ({e})")

    @property
    def ok(self):
        return self.det is not None

    def close(self):
        if self.det is not None:
            try:
                self.det.close()
            except Exception:
                pass
            self.det = None

    def _raw(self, bgr):
        if self.det is None or bgr.size == 0:
            return None
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        try:
            res = self.det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
        except Exception:
            return None
        dets = getattr(res, "detections", None)
        if not dets:
            return None
        d = max(dets, key=lambda x: x.bounding_box.width * x.bounding_box.height)
        h, w = bgr.shape[:2]
        kp = d.keypoints
        if kp is not None and len(kp) > max(EYE_L, EYE_R):
            el = np.array([kp[EYE_L].x * w, kp[EYE_L].y * h], np.float64)
            er = np.array([kp[EYE_R].x * w, kp[EYE_R].y * h], np.float64)
            ed = float(np.linalg.norm(er - el))
            if ed > 2.0:
                c = (el + er) * 0.5
                return (float(c[0]), float(c[1]), ed)
        bb = d.bounding_box
        if bb.width < 8:
            return None
        return (bb.origin_x + bb.width * 0.5,
                bb.origin_y + bb.height * 0.42,
                bb.width * 0.42)

    def find(self, bgr, near=None):
        """near = (cx, cy, eye_dist) hint; the ROI is cropped and upscaled around
        it, which is what makes a stylized face detectable at all."""
        if near is not None:
            cx, cy, ed = near
            half = max(32.0, ed * 3.2)
            h, w = bgr.shape[:2]
            x0 = int(max(0, cx - half)); x1 = int(min(w, cx + half))
            y0 = int(max(0, cy - half)); y1 = int(min(h, cy + half))
            if x1 - x0 >= 24 and y1 - y0 >= 24:
                roi = bgr[y0:y1, x0:x1]
                up = float(np.clip(288.0 / max(roi.shape[0], roi.shape[1]), 1.0, 4.0))
                if up > 1.01:
                    roi = cv2.resize(roi, (int(roi.shape[1] * up), int(roi.shape[0] * up)),
                                     interpolation=cv2.INTER_CUBIC)
                r = self._raw(roi)
                if r is not None:
                    return (x0 + r[0] / up, y0 + r[1] / up, r[2] / up)
        return self._raw(bgr)


class FingerWindowPaste:
    """Puts the generated crop back exactly where it was taken from, producing
    a full-resolution frame that is pixel-aligned with the driving video.

    The swap model places the reference character's head where it wants, not
    where the real head is, so the head inside the window drifts. auto_align
    measures that drift per frame from the eye line of both faces and cancels
    it with a warp that is local to the head, leaving the background pinned."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_images": ("IMAGE",),
                "generated_images": ("IMAGE",),
                "region": ("FINGERWINDOW_REGION",),
            },
            "optional": {
                "edge_feather": ("INT", {"default": 0, "min": 0, "max": 128, "step": 1,
                    "tooltip": "Soft blend at the crop border. Leave 0 when the crop already "
                               "covers the whole window union - the seam is never visible."}),
                "auto_align": ("BOOLEAN", {"default": True,
                    "tooltip": "Snap the generated head onto the real head by moving and "
                               "scaling the paste rectangle. Rigid: the generated image is "
                               "never deformed. Measured per frame, smoothed, nothing to tune."}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("images", "info")
    FUNCTION = "run"
    CATEGORY = "FingerWindow"
    DESCRIPTION = ("Inverse of FingerWindowRegion. Head-drift correction is applied to "
                   "the paste transform, not to the pixels.")

    # rejection gates, in units of the measured face size
    _MAX_OFFSET = 0.9
    _MIN_SCALE, _MAX_SCALE = 0.6, 1.7
    _CLAMP_SCALE = (0.90, 1.12)

    def run(self, original_images, generated_images, region, edge_feather=0,
            auto_align=True):
        orig = _tensor_batch_to_bgr_list(original_images)
        gen = _tensor_batch_to_bgr_list(generated_images)
        if not gen:
            return (original_images, "no generated frames")

        x0, y0, rw, rh = region["rect"]
        fh, fw = orig[0].shape[:2]
        gh, gw = gen[0].shape[:2]
        n_gen = len(gen)

        align = None
        note = "auto_align off"
        if auto_align:
            align, note = self._measure(orig, gen, region, gw, gh)

        out = []
        for i, frame in enumerate(orig):
            g = gen[min(i, n_gen - 1)]

            if align is None:
                X0, Y0, W, H = x0, y0, rw, rh
            else:
                cdx, cdy, sz, dx, dy, lsc = align[i]
                sc = float(np.clip(math.exp(lsc), *self._CLAMP_SCALE))
                W = max(2, int(round(rw * sc)))
                H = max(2, int(round(rh * sc)))
                # full-frame position of the real eye line
                pdx = x0 + cdx * rw / float(gw)
                pdy = y0 + cdy * rh / float(gh)
                # generated eye line, placed on top of it
                cgx, cgy = cdx - dx, cdy - dy
                X0 = int(round(pdx - cgx * W / float(gw)))
                Y0 = int(round(pdy - cgy * H / float(gh)))

            gr = g if (W == gw and H == gh) else cv2.resize(
                g, (W, H), interpolation=cv2.INTER_LANCZOS4 if W > gw else cv2.INTER_AREA)

            sx, sy = max(0, -X0), max(0, -Y0)
            dx0, dy0 = max(0, X0), max(0, Y0)
            pw = min(W - sx, fw - dx0)
            ph = min(H - sy, fh - dy0)
            if pw <= 0 or ph <= 0:
                out.append(frame)
                continue

            patch = gr[sy:sy + ph, sx:sx + pw]
            comp = frame.copy()
            if edge_feather > 0:
                mk = np.zeros((H, W), np.uint8)
                cv2.rectangle(mk, (edge_feather, edge_feather),
                              (W - edge_feather - 1, H - edge_feather - 1), 255, -1)
                k = edge_feather * 2 + 1
                al = (cv2.GaussianBlur(mk, (k, k), 0).astype(np.float32) / 255.0)
                al = al[sy:sy + ph, sx:sx + pw, None]
                roi = comp[dy0:dy0 + ph, dx0:dx0 + pw].astype(np.float32)
                comp[dy0:dy0 + ph, dx0:dx0 + pw] = (
                    patch.astype(np.float32) * al + roi * (1.0 - al)
                ).clip(0, 255).astype(np.uint8)
            else:
                comp[dy0:dy0 + ph, dx0:dx0 + pw] = patch
            out.append(comp)

        info = f"{len(out)} frames, rect=({x0},{y0},{rw}x{rh}), gen frames={n_gen}; {note}"
        print(f"[FingerWindowPaste] {info}")
        return (_bgr_list_to_tensor_batch(out), info)

    def _measure(self, orig, gen, region, gw, gh):
        """Per-frame eye-line of the real head vs the generated head, both in
        generated-crop space. -> (N,6) array [cdx, cdy, size, dx, dy, log_scale]"""
        det = _FaceDetector()
        if not det.ok:
            return None, "auto_align skipped: no face model"

        x0, y0, rw, rh = region["rect"]
        n_gen = len(gen)
        n = len(orig)
        raw = np.zeros((n, 6), np.float64)
        valid = np.zeros(n, bool)
        hint_d = hint_g = None
        try:
            for i, frame in enumerate(orig):
                crop = frame[y0:y0 + rh, x0:x0 + rw]
                if crop.shape[1] != gw or crop.shape[0] != gh:
                    crop = cv2.resize(crop, (gw, gh), interpolation=cv2.INTER_AREA)
                fd = det.find(crop, hint_d)
                if fd is None:
                    continue
                hint_d = fd
                fg = det.find(gen[min(i, n_gen - 1)], fd)
                if fg is None and hint_g is not None:
                    fg = det.find(gen[min(i, n_gen - 1)], hint_g)
                if fg is None:
                    continue
                hint_g = fg
                size = fd[2] * 2.2
                dx, dy = fd[0] - fg[0], fd[1] - fg[1]
                sc = fd[2] / max(1e-3, fg[2])
                if math.hypot(dx, dy) > self._MAX_OFFSET * size:
                    continue
                if not (self._MIN_SCALE <= sc <= self._MAX_SCALE):
                    continue
                raw[i] = (fd[0], fd[1], size, dx, dy, math.log(sc))
                valid[i] = True
        finally:
            det.close()

        hits = int(valid.sum())
        if hits < 3:
            return None, f"auto_align skipped: face pair found on {hits}/{n} frames"
        a = _fill_and_smooth(raw, valid, med=15, box=21)
        mdx, mdy = float(np.median(a[:, 3])), float(np.median(a[:, 4]))
        msc = float(np.median(np.exp(a[:, 5])))
        return a, (f"auto_align on {hits}/{n} frames, median shift "
                   f"({mdx:+.1f},{mdy:+.1f}) px, scale {msc:.3f} (crop space)")


class FingerWindowComposite:
    """Reveals the screen-aligned stylized frames through the tracked quad."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "original_images": ("IMAGE", {"tooltip": "Driving video frames"}),
                "stylized_images": ("IMAGE", {"tooltip": "SAME framing, character-swapped / restyled, "
                                                         "pixel-aligned with the driving frames"}),
                "track": ("FINGERWINDOW_TRACK",),
            },
            "optional": {
                "feather": ("INT", {"default": 3, "min": 0, "max": 64, "step": 1,
                    "tooltip": "Soft edge on the window mask, in pixels"}),
                "refract_strength": ("FLOAT", {"default": 9.0, "min": 0.0, "max": 60.0, "step": 0.5,
                    "tooltip": "Peak displacement, in pixels, at the very border of the window. "
                               "The middle of the pane stays perfectly aligned. 0 = flat glass."}),
                "motion_drag": ("FLOAT", {"default": 14.0, "min": 0.0, "max": 120.0, "step": 0.5,
                    "tooltip": "Extra drag of the rim, driven by hand velocity. Rim only - it "
                               "cannot slide the middle of the window."}),
                "pinch_bulge": ("FLOAT", {"default": 10.0, "min": 0.0, "max": 120.0, "step": 0.5,
                    "tooltip": "Extra rim bend while the fingers open/close the window"}),
                "chroma_shift": ("FLOAT", {"default": 2.5, "min": 0.0, "max": 20.0, "step": 0.5,
                    "tooltip": "Chromatic aberration in the rim"}),
                "pinch_zoom": ("FLOAT", {"default": 0.0, "min": -2.0, "max": 2.0, "step": 0.05,
                    "tooltip": "0 = the window only crops more/less (matches the reference). "
                               ">0 = the content also zooms as you open the fingers."}),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "FingerWindow"
    DESCRIPTION = ("Screen-aligned reveal: inside the finger quad you see the stylized "
                   "version of exactly the same part of the scene. Light bends only in a "
                   "rim along the border, like a bevelled pane; the middle stays aligned. "
                   "No border is drawn.")

    def run(self, original_images, stylized_images, track, feather=3,
            refract_strength=9.0, motion_drag=14.0, pinch_bulge=10.0,
            chroma_shift=2.5, pinch_zoom=0.0):

        orig = _tensor_batch_to_bgr_list(original_images)
        sty = _tensor_batch_to_bgr_list(stylized_images)
        if not sty:
            return (original_images,)
        h, w = orig[0].shape[:2]
        if sty[0].shape[:2] != (h, w):
            sty = [cv2.resize(s, (w, h), interpolation=cv2.INTER_LANCZOS4) for s in sty]
        n_sty = len(sty)

        quads = track["quads"]
        presences = track.get("presence") or [1.0] * len(quads)

        prev_c, prev_area = None, None
        vel = np.zeros(2, np.float32)
        darea = 0.0
        areas = [float(_polygon_area([tuple(p) for p in q]))
                 for q in quads if q is not None]
        area_ref = float(np.median(areas)) if areas else 1.0

        out_frames = []
        for i, frame in enumerate(orig):
            quad = quads[i] if i < len(quads) else None
            presence = float(presences[i]) if i < len(presences) else 0.0
            if quad is None or presence <= 0.01:
                out_frames.append(frame)
                prev_c = prev_area = None
                continue

            c, u, v, hw, hh = _quad_axes(quad)
            area = max(1.0, float(_polygon_area([tuple(p) for p in quad])))
            if prev_c is not None:
                raw_v = (c - prev_c) / max(1.0, math.hypot(hw, hh))
                vel = 0.5 * vel + 0.5 * raw_v.astype(np.float32)
            if prev_area is not None:
                darea = 0.5 * darea + 0.5 * float((area - prev_area) / prev_area)
            prev_c, prev_area = c, area

            pad = feather + 3
            x0 = max(0, int(math.floor(quad[:, 0].min())) - pad)
            y0 = max(0, int(math.floor(quad[:, 1].min())) - pad)
            x1 = min(w, int(math.ceil(quad[:, 0].max())) + pad)
            y1 = min(h, int(math.ceil(quad[:, 1].max())) + pad)
            if x1 - x0 < 2 or y1 - y0 < 2:
                out_frames.append(frame)
                continue
            rw, rh = x1 - x0, y1 - y0

            sty_frame = sty[min(i, n_sty - 1)]

            bulge = max(0.0, refract_strength +
                        float(np.clip(darea, -1.0, 1.0)) * pinch_bulge)
            vu = float(vel[0] * u[0] + vel[1] * u[1])
            vv = float(vel[0] * v[0] + vel[1] * v[1])
            drag_u = float(np.clip(vu, -0.6, 0.6)) * motion_drag
            drag_v = float(np.clip(vv, -0.6, 0.6)) * motion_drag
            gdx = drag_u * u[0] + drag_v * v[0]
            gdy = drag_u * u[1] + drag_v * v[1]
            zoom = 1.0
            if pinch_zoom != 0.0 and area_ref > 1.0:
                zoom = float(np.clip(1.0 + pinch_zoom * ((area / area_ref) - 1.0), 0.25, 4.0))

            flat = (bulge < 1e-3 and abs(gdx) < 1e-3 and abs(gdy) < 1e-3
                    and chroma_shift <= 0 and abs(zoom - 1.0) < 1e-3)

            if flat:
                warped = sty_frame[y0:y1, x0:x1]
            else:
                yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)

                # distance to the nearest window edge, and that edge's inward
                # normal. The pane is flat in the middle and only bends light
                # in a rim of fixed pixel width along the border.
                dd, nn = [], []
                for e in range(4):
                    pa, pb = quad[e], quad[(e + 1) % 4]
                    ex, ey = float(pb[0] - pa[0]), float(pb[1] - pa[1])
                    ln = math.hypot(ex, ey)
                    if ln < 1e-3:
                        continue
                    nex, ney = -ey / ln, ex / ln          # inward, y-down, CW quad
                    dd.append((xx - float(pa[0])) * nex + (yy - float(pa[1])) * ney)
                    nn.append((nex, ney))
                if not dd:
                    warped = sty_frame[y0:y1, x0:x1]
                else:
                    D = np.stack(dd, 0)
                    sel = np.argmin(D, axis=0)
                    d = np.take_along_axis(D, sel[None], 0)[0]
                    nn = np.asarray(nn, np.float32)
                    nx_map, ny_map = nn[:, 0][sel], nn[:, 1][sel]

                    short = max(2.0, min(hw, hh))
                    rim = min(0.07 * math.hypot(2 * hw, 2 * hh), 0.45 * short)
                    rim = float(np.clip(max(rim, bulge * 1.5), 3.0, 0.9 * short))
                    k = np.clip(1.0 - d / rim, 0.0, 1.0).astype(np.float32) ** 2

                    if abs(zoom - 1.0) >= 1e-3:
                        sx = c[0] + (xx - c[0]) / zoom
                        sy = c[1] + (yy - c[1]) / zoom
                    else:
                        sx, sy = xx, yy

                    # sampling is pulled INWARD, so nothing outside the window
                    # can ever leak into it
                    offx = (nx_map * bulge + gdx) * k
                    offy = (ny_map * bulge + gdy) * k
                    map_x = (sx + offx).astype(np.float32)
                    map_y = (sy + offy).astype(np.float32)
                    warped = cv2.remap(sty_frame, map_x, map_y, cv2.INTER_LINEAR,
                                       borderMode=cv2.BORDER_REPLICATE)
                    if chroma_shift > 0:
                        cs = (k * chroma_shift).astype(np.float32)
                        g_ch = warped[:, :, 1]
                        r_ch = cv2.remap(sty_frame[:, :, 2],
                                         (map_x + nx_map * cs).astype(np.float32),
                                         (map_y + ny_map * cs).astype(np.float32),
                                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        b_ch = cv2.remap(sty_frame[:, :, 0],
                                         (map_x - nx_map * cs).astype(np.float32),
                                         (map_y - ny_map * cs).astype(np.float32),
                                         cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                        warped = cv2.merge([b_ch, g_ch, r_ch])

            mask = np.zeros((rh, rw), np.uint8)
            local = (quad - np.array([x0, y0], np.float32)).astype(np.int32)
            cv2.fillPoly(mask, [local], 255)
            if feather > 0:
                k = feather * 2 + 1
                mask = cv2.GaussianBlur(mask, (k, k), 0)
            a = (mask.astype(np.float32) / 255.0 * presence)[..., None]

            comp = frame.copy()
            roi = comp[y0:y1, x0:x1].astype(np.float32)
            comp[y0:y1, x0:x1] = (warped.astype(np.float32) * a +
                                  roi * (1.0 - a)).clip(0, 255).astype(np.uint8)

            out_frames.append(comp)

        return (_bgr_list_to_tensor_batch(out_frames),)


class FingerWindowPreview:
    """Draws the tracked quad and the generation region on the driving video,
    so tracking can be sanity-checked before spending GPU time."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "track": ("FINGERWINDOW_TRACK",),
            },
            "optional": {
                "region": ("FINGERWINDOW_REGION",),
            },
        }

    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("images",)
    FUNCTION = "run"
    CATEGORY = "FingerWindow"
    DESCRIPTION = "Debug overlay: window quad (green), generation region (magenta)."

    def run(self, images, track, region=None):
        frames = _tensor_batch_to_bgr_list(images)
        quads = track["quads"]
        presences = track.get("presence") or [1.0] * len(quads)
        out = []
        for i, f in enumerate(frames):
            g = f.copy()
            if region is not None:
                x0, y0, rw, rh = region["rect"]
                cv2.rectangle(g, (x0, y0), (x0 + rw, y0 + rh), (255, 0, 255), 2)
            q = quads[i] if i < len(quads) else None
            if q is not None:
                cv2.polylines(g, [q.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
                for j, p in enumerate(q):
                    cv2.circle(g, (int(p[0]), int(p[1])), 5, (0, 255, 255), -1)
                    cv2.putText(g, str(j), (int(p[0]) + 6, int(p[1]) - 6),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1, cv2.LINE_AA)
                cv2.putText(g, f"presence {presences[i]:.2f}", (12, 28),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2, cv2.LINE_AA)
            out.append(g)
        return (_bgr_list_to_tensor_batch(out),)


# --------------------------------------------------------------------------
# face detection (used by the region node and the legacy reference crop)
# --------------------------------------------------------------------------

_FACE_MODEL_FAILED = False


def _ensure_face_model():
    global _FACE_MODEL_FAILED
    if os.path.isfile(_FACE_MODEL_PATH) and os.path.getsize(_FACE_MODEL_PATH) > 10000:
        return True
    if _FACE_MODEL_FAILED:
        return False
    ok = _ensure_file(_FACE_MODEL_PATH, _FACE_MODEL_URL, "blaze_face_short_range.tflite")
    _FACE_MODEL_FAILED = not ok
    return ok


def _detect_face_mediapipe(frame_bgr, detection_confidence):
    from mediapipe.tasks.python.vision import FaceDetector, FaceDetectorOptions
    detector = FaceDetector.create_from_options(FaceDetectorOptions(
        base_options=BaseOptions(model_asset_path=_FACE_MODEL_PATH),
        running_mode=RunningMode.IMAGE,
        min_detection_confidence=detection_confidence,
    ))
    try:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        res = detector.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
    finally:
        detector.close()
    dets = getattr(res, "detections", None)
    if not dets:
        return None
    det = max(dets, key=lambda d: d.bounding_box.width * d.bounding_box.height)
    bb = det.bounding_box
    h, w = frame_bgr.shape[:2]
    eyes = None
    kp = det.keypoints
    if kp is not None and len(kp) > max(EYE_L, EYE_R):
        eyes = ((kp[EYE_L].x * w, kp[EYE_L].y * h),
                (kp[EYE_R].x * w, kp[EYE_R].y * h))
    return (float(bb.origin_x), float(bb.origin_y),
            float(bb.width), float(bb.height), eyes)


def _detect_face_opencv(frame_bgr):
    gray = cv2.equalizeHist(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY))
    h, w = gray.shape[:2]
    min_side = max(32, min(w, h) // 12)
    base = cv2.data.haarcascades
    for name in ("haarcascade_frontalface_alt2.xml", "haarcascade_frontalface_default.xml"):
        cascade = cv2.CascadeClassifier(base + name)
        if cascade.empty():
            continue
        faces = cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5,
                                         minSize=(min_side, min_side))
        if len(faces):
            x, y, fw, fh = max(faces, key=lambda f: f[2] * f[3])
            eyes = None
            eye_cascade = cv2.CascadeClassifier(base + "haarcascade_eye.xml")
            if not eye_cascade.empty():
                roi = gray[y:y + int(fh * 0.6), x:x + fw]
                found = eye_cascade.detectMultiScale(roi, scaleFactor=1.1, minNeighbors=6)
                if len(found) >= 2:
                    found = sorted(found, key=lambda e: e[2] * e[3])[-2:]
                    pts = sorted([(x + ex + ew / 2.0, y + ey + eh / 2.0)
                                  for ex, ey, ew, eh in found], key=lambda p: p[0])
                    eyes = (pts[0], pts[1])
            return (float(x), float(y), float(fw), float(fh), eyes)
    return None


def _detect_face(frame_bgr, detection_confidence):
    if _ensure_face_model():
        try:
            found = _detect_face_mediapipe(frame_bgr, detection_confidence)
            if found is not None:
                return found, "mediapipe"
        except Exception as e:
            print(f"[FingerWindow] mediapipe face detector failed ({e}); OpenCV fallback")
    found = _detect_face_opencv(frame_bgr)
    return (found, "opencv") if found is not None else (None, "none")


class FingerWindowRefCrop:
    """Face-aware framing of a reference head photo. Kept for reference prep;
    it is NOT part of the window pipeline."""

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "width": ("INT", {"default": 448, "min": 64, "max": 4096, "step": 8}),
                "height": ("INT", {"default": 448, "min": 64, "max": 4096, "step": 8}),
            },
            "optional": {
                "zoom": ("FLOAT", {"default": 1.6, "min": 1.0, "max": 6.0, "step": 0.05}),
                "vertical_shift": ("FLOAT", {"default": -0.06, "min": -0.5, "max": 0.5, "step": 0.01}),
                "level_eyes": ("BOOLEAN", {"default": True}),
                "max_tilt_deg": ("FLOAT", {"default": 45.0, "min": 0.0, "max": 90.0, "step": 1.0}),
                "detection_confidence": ("FLOAT", {"default": 0.4, "min": 0.1, "max": 1.0, "step": 0.05}),
            },
        }

    RETURN_TYPES = ("IMAGE", "STRING")
    RETURN_NAMES = ("image", "info")
    FUNCTION = "run"
    CATEGORY = "FingerWindow"

    def run(self, image, width, height, zoom=1.6, vertical_shift=-0.06,
            level_eyes=True, max_tilt_deg=45.0, detection_confidence=0.4):
        frame = _tensor_batch_to_bgr_list(image[:1])[0]
        h, w = frame.shape[:2]
        found, backend = _detect_face(frame, detection_confidence)
        if found is None:
            cx, cy = w / 2.0, h / 2.0
            face_h = min(w, h) / zoom
            angle = 0.0
            note = "NO FACE DETECTED - centre crop"
        else:
            fx, fy, fw, fh, eyes = found
            face_h = fh
            cx = fx + fw / 2.0
            cy = fy + fh * 0.35
            angle = 0.0
            if level_eyes and eyes is not None:
                (elx, ely), (erx, ery) = eyes
                angle = float(np.degrees(np.arctan2(ery - ely, erx - elx)))
                angle = float(np.clip(angle, -max_tilt_deg, max_tilt_deg))
            note = f"[{backend}] face {int(fw)}x{int(fh)} tilt={angle:.1f}deg"
        crop_h = max(8.0, face_h * zoom)
        scale = height / crop_h
        M = cv2.getRotationMatrix2D((float(cx), float(cy)), angle, scale)
        M[0, 2] += width / 2.0 - cx
        M[1, 2] += height / 2.0 - cy + vertical_shift * height
        out = cv2.warpAffine(frame, M, (int(width), int(height)),
                             flags=cv2.INTER_LANCZOS4, borderMode=cv2.BORDER_REPLICATE)
        info = f"{note} -> {width}x{height}"
        print(f"[FingerWindowRefCrop] {info}")
        return (_bgr_list_to_tensor_batch([out]), info)


NODE_CLASS_MAPPINGS = {
    "FingerWindowTrack": FingerWindowTrack,
    "FingerWindowRegion": FingerWindowRegion,
    "FingerWindowPaste": FingerWindowPaste,
    "FingerWindowComposite": FingerWindowComposite,
    "FingerWindowPreview": FingerWindowPreview,
    "FingerWindowRefCrop": FingerWindowRefCrop,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "FingerWindowTrack": "Finger Window Track",
    "FingerWindowRegion": "Finger Window Region (crop what the window can show)",
    "FingerWindowPaste": "Finger Window Paste (crop -> full frame)",
    "FingerWindowComposite": "Finger Window Composite (screen-aligned reveal)",
    "FingerWindowPreview": "Finger Window Preview (tracking debug)",
    "FingerWindowRefCrop": "Finger Window Ref Crop (face-aware framing)",
}
