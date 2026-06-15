"""Face detection + lightweight tracking (InsightFace SCRFD + IoU tracker).

Detects faces per sampled frame and links them into stable tracklets with a
small greedy IoU/centroid tracker (dependency-free stand-in for ByteTrack —
swap later behind this module). Also records mouth-openness from 106-pt
landmarks when available, which feeds the active-speaker scorer.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FaceBox:
    track_id: int
    frame: int
    x: float
    y: float
    w: float
    h: float
    score: float
    cx: float           # centre x (pixels)
    cy: float           # centre y (pixels)
    mouth_open: float   # normalized 0..1-ish, 0 if unknown


def build_app(device: str = "cuda"):
    from insightface.app import FaceAnalysis  # lazy import

    providers = (
        ["CUDAExecutionProvider", "CPUExecutionProvider"]
        if device == "cuda"
        else ["CPUExecutionProvider"]
    )
    app = FaceAnalysis(name="buffalo_l", providers=providers)
    app.prepare(ctx_id=0 if device == "cuda" else -1, det_size=(640, 640))
    return app


def detect_and_track(frames, *, device: str = "cuda", app=None) -> list[FaceBox]:
    app = app or build_app(device)
    tracker = _IoUTracker()
    out: list[FaceBox] = []
    for fi, frame in enumerate(frames):
        dets = []
        for f in app.get(frame):
            x1, y1, x2, y2 = [float(v) for v in f.bbox]
            dets.append((x1, y1, x2 - x1, y2 - y1, float(getattr(f, "det_score", 1.0)), _mouth_open(f)))
        out.extend(tracker.update(fi, dets))
    return out


def _mouth_open(face) -> float:
    """Vertical mouth opening normalized by face height (best-effort)."""
    lmk = getattr(face, "landmark_2d_106", None)
    if lmk is None:
        return 0.0
    try:
        lmk = np.asarray(lmk)
        # 106-pt outer mouth: upper-lip top ~52, lower-lip bottom ~57 (approx).
        upper, lower = lmk[52], lmk[57]
        h = float(np.linalg.norm(face.bbox[3] - face.bbox[1])) or 1.0
        return float(abs(lower[1] - upper[1]) / h)
    except Exception:
        return 0.0


class _IoUTracker:
    """Greedy IoU/centroid association across consecutive frames."""

    def __init__(self, iou_thr: float = 0.3, max_skip: int = 5) -> None:
        self.iou_thr = iou_thr
        self.max_skip = max_skip
        self._next_id = 0
        self._tracks: dict[int, tuple] = {}   # id -> (x,y,w,h)
        self._last_seen: dict[int, int] = {}

    def update(self, frame: int, dets: list[tuple]) -> list[FaceBox]:
        results: list[FaceBox] = []
        used: set[int] = set()
        for (x, y, w, h, score, mouth) in dets:
            tid = self._match((x, y, w, h), used)
            if tid is None:
                tid = self._next_id
                self._next_id += 1
            used.add(tid)
            self._tracks[tid] = (x, y, w, h)
            self._last_seen[tid] = frame
            results.append(
                FaceBox(tid, frame, x, y, w, h, score, x + w / 2, y + h / 2, mouth)
            )
        self._evict(frame)
        return results

    def _match(self, box, used) -> int | None:
        best, best_iou = None, self.iou_thr
        for tid, tb in self._tracks.items():
            if tid in used:
                continue
            iou = _iou(box, tb)
            if iou >= best_iou:
                best, best_iou = tid, iou
        return best

    def _evict(self, frame: int) -> None:
        dead = [tid for tid, seen in self._last_seen.items() if frame - seen > self.max_skip]
        for tid in dead:
            self._tracks.pop(tid, None)
            self._last_seen.pop(tid, None)


def _iou(a, b) -> float:
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    union = aw * ah + bw * bh - inter
    return inter / union if union > 0 else 0.0
