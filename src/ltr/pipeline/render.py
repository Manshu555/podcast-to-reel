"""Stage [6] render — assemble the final vertical clip with FFmpeg + NVENC.

Cuts [start, end] (PTS reset to 0), applies the active-speaker crop as a moving
1-D pan driven by `sendcmd`, scales to 1080x1920, and burns the .ass captions via
libass. Falls back to a centre crop when there's no trajectory. Uses h264_nvenc
on GPU (approach.md section 2).

Note: the .ass and the generated .cmds file are referenced by basename and ffmpeg
runs with cwd = the output dir, which sidesteps Windows filter-path escaping.
"""

from __future__ import annotations

import subprocess
from pathlib import Path

from ltr.pipeline.ingest import probe
from ltr.pipeline.reframe.crop import CropKeyframe

OUT_W, OUT_H = 1080, 1920


def render_clip(
    source: Path,
    out_path: Path,
    *,
    start: float,
    end: float,
    src_w: int,
    src_h: int,
    crop_path: list[CropKeyframe] | None = None,
    ass_path: Path | None = None,
    device: str = "cuda",
) -> Path:
    workdir = out_path.parent
    workdir.mkdir(parents=True, exist_ok=True)
    crop_w = _even(round(src_h * OUT_W / OUT_H))
    crop_h = _even(src_h)

    vf: list[str] = []
    if crop_path:
        cmds = workdir / (out_path.stem + ".cmds")
        _write_sendcmd(cmds, crop_path, src_w=src_w, crop_w=crop_w)
        x0 = _clamp_x(crop_path[0].cx * src_w - crop_w / 2, src_w, crop_w)
        vf.append(f"sendcmd=f='{cmds.name}'")
        vf.append(f"crop=w={crop_w}:h={crop_h}:x={x0:.0f}:y=0")
    else:
        vf.append(f"crop=w={crop_w}:h={crop_h}:x=(in_w-{crop_w})/2:y=0")
    vf.append(f"scale={OUT_W}:{OUT_H}:flags=lanczos")
    vf.append("setsar=1")
    if ass_path is not None:
        vf.append(f"subtitles='{ass_path.name}'")

    vcodec = (
        ["-c:v", "h264_nvenc", "-preset", "p5", "-cq", "23"]
        if device == "cuda"
        else ["-c:v", "libx264", "-crf", "20", "-preset", "medium"]
    )
    cmd = [
        "ffmpeg", "-y",
        "-ss", f"{start:.3f}", "-t", f"{max(0.1, end - start):.3f}",
        "-i", str(source.resolve()),
        "-vf", ",".join(vf),
        *vcodec,
        "-c:a", "aac", "-b:a", "160k",
        "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        out_path.name,
    ]
    subprocess.run(cmd, cwd=workdir, capture_output=True, text=True, check=True)
    return out_path


def make_thumbnail(clip_path: Path, out_path: Path, *, at: float = 0.4) -> Path:
    ts = max(0.0, probe(clip_path).get("duration", 2.0) * at)
    cmd = [
        "ffmpeg", "-y", "-ss", f"{ts:.2f}", "-i", str(clip_path.resolve()),
        "-frames:v", "1", "-q:v", "3", str(out_path),
    ]
    subprocess.run(cmd, capture_output=True, text=True, check=True)
    return out_path


# --- helpers ----------------------------------------------------------------

def _write_sendcmd(path: Path, keyframes: list[CropKeyframe], *, src_w: int, crop_w: int) -> None:
    lines = ["# generated crop pan (clip-relative seconds)"]
    for kf in keyframes:
        x = _clamp_x(kf.cx * src_w - crop_w / 2, src_w, crop_w)
        lines.append(f"{kf.t:.3f} crop x {x:.0f};")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _clamp_x(x: float, src_w: int, crop_w: int) -> float:
    return float(max(0.0, min(x, src_w - crop_w)))


def _even(n: float) -> int:
    n = int(round(n))
    return n - (n % 2)
