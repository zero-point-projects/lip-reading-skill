# /// script
# requires-python = "==3.11.*"
# dependencies = [
#   "torch==2.6.0", "torchvision==0.21.0", "torchaudio==2.6.0",
#   "mediapipe==0.10.35", "av==12.3.0", "opencv-contrib-python==5.1.0.95",
#   "numpy==2.4.6", "scipy==1.17.1", "scikit-image==0.26.0", "six==1.17.0", "matplotlib==3.11.2",
# ]
# [[tool.uv.index]]
# name = "pytorch-cu124"
# url = "https://download.pytorch.org/whl/cu124"
# explicit = true
# [tool.uv.sources]
# torch = { index = "pytorch-cu124", marker = "sys_platform != 'darwin'" }
# torchvision = { index = "pytorch-cu124", marker = "sys_platform != 'darwin'" }
# torchaudio = { index = "pytorch-cu124", marker = "sys_platform != 'darwin'" }
# ///
"""Read lips from a video. Runs only on this computer: no uploads, and the sound is never used.

lipread.py VIDEO [--start S] [--end S] [--face N] [--crop-only] [--out DIR]

--face counts faces from left to right, starting at 1. Default: the biggest face.
Always look at DIR/check_*.jpg to confirm the right person and a clear mouth.
"""
import argparse
import os
import subprocess
import sys
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("GLOG_minloglevel", "2")
if not sys.flags.utf8_mode:  # the engine reads UTF-8 files without saying so
    sys.exit(subprocess.call([sys.executable, "-X", "utf8", *sys.argv]))
HOME = Path(os.environ.get("LIP_READING_HOME") or Path.home() / ".lip-reading")
if not (HOME / "engine" / "pipelines").is_dir():
    sys.exit("Not set up yet. Run setup.py first (it is next to this script).")
sys.path.insert(0, str(HOME / "engine"))

import av  # noqa: E402
import cv2  # noqa: E402
import numpy as np  # noqa: E402

FPS = 25
MAX_SIDE = 1280
WINDOW = 12.0  # seconds per reading; long windows run out of graphics memory


def read_frames(path, start, end):
    """Frames at a steady 25 fps between start and end, as RGB arrays."""
    frames, nxt = [], start
    with av.open(str(path)) as box:
        if not box.streams.video:
            sys.exit("No video in that file.")
        stream = box.streams.video[0]
        stream.thread_type = "AUTO"
        first = float((stream.start_time or 0) * stream.time_base)
        if start > 1:
            box.seek(int((start + first) / stream.time_base), stream=stream)
        for f in box.decode(stream):
            if f.pts is None:
                continue
            t = float(f.pts * stream.time_base) - first
            if t < start - 0.5 / FPS:
                continue
            if t >= end:
                break
            img = f.to_ndarray(format="rgb24")
            turn = int(getattr(f, "rotation", 0) or 0) % 360
            if turn:
                img = np.rot90(img, turn // 90).copy()
            side = max(img.shape[:2])
            if side > MAX_SIDE:
                s = MAX_SIDE / side
                img = cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            while nxt <= t + 0.5 / FPS and nxt < end:
                frames.append(img)
                nxt += 1 / FPS
    return frames


def find_faces(frames):
    """Per frame: list of (box x, y, w, h, 4 points: right eye, left eye, nose, mouth)."""
    import mediapipe as mp
    from mediapipe.tasks.python import BaseOptions, vision

    # Read the bytes ourselves: the library mishandles some Windows paths.
    data = (HOME / "models" / "blaze_face_short_range.tflite").read_bytes()
    opts = vision.FaceDetectorOptions(
        base_options=BaseOptions(model_asset_buffer=data), min_detection_confidence=0.5)
    out = []
    with vision.FaceDetector.create_from_options(opts) as det:
        def run(img, ox=0, oy=0):
            res = det.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=np.ascontiguousarray(img)))
            h, w = img.shape[:2]
            return [((d.bounding_box.origin_x + ox, d.bounding_box.origin_y + oy,
                      d.bounding_box.width, d.bounding_box.height),
                     np.array([[k.x * w + ox, k.y * h + oy] for k in d.keypoints[:4]], dtype=float))
                    for d in res.detections]

        for img in frames:
            found = run(img)
            if not found:  # small or far faces: look again in overlapping parts
                h, w = img.shape[:2]
                th, tw = int(h * 0.6), int(w * 0.6)
                for oy in (0, h - th):
                    for ox in (0, (w - tw) // 2, w - tw):
                        for b, p in run(img[oy:oy + th, ox:ox + tw], ox, oy):
                            c = p.mean(0)
                            if all(np.hypot(*(c - q.mean(0))) > b[2] * 0.4 for _, q in found):
                                found.append((b, p))
            out.append(found)
    return out


def track(faces):
    """Join faces across frames. Returns tracks as {frame: (box, points)}."""
    tracks = []
    for i, found in enumerate(faces):
        used = set()
        for tr in sorted(tracks, key=len, reverse=True):
            last = max(tr)
            if i - last > FPS:
                continue
            box, pts = tr[last]
            best = None
            for j, (b, p) in enumerate(found):
                gap = np.hypot(*(p.mean(0) - pts.mean(0)))
                if j not in used and gap < 0.6 * box[2] and 0.6 < b[2] / box[2] < 1.7:
                    if best is None or gap < best[0]:
                        best = (gap, j)
            if best:
                used.add(best[1])
                tr[i] = found[best[1]]
        tracks += [{i: f} for j, f in enumerate(found) if j not in used]
    keep = [t for t in tracks if len(t) >= max(10, 0.2 * len(faces))]
    return sorted(keep, key=lambda t: np.median([p[:, 0].mean() for _, p in t.values()]))


def save_check(frames, tracks, pick, crops, path):
    i = sorted(tracks[pick])[len(tracks[pick]) // 2]
    img = frames[i].copy()
    for n, t in enumerate(tracks):
        if i in t:
            x, y, w, h = map(int, t[i][0])
            col = (0, 255, 0) if n == pick else (255, 60, 60)
            cv2.rectangle(img, (x, y), (x + w, y + h), col, 3)
            cv2.putText(img, str(n + 1), (x, max(30, y - 8)), cv2.FONT_HERSHEY_SIMPLEX, 1.1, col, 3)
    img = cv2.resize(img, (768, int(img.shape[0] * 768 / img.shape[1])))
    idx = np.linspace(0, len(crops) - 1, 8).astype(int)
    strip = cv2.cvtColor(np.hstack([crops[k] for k in idx]), cv2.COLOR_GRAY2RGB)
    cv2.imencode(".jpg", cv2.cvtColor(np.vstack([img, strip]), cv2.COLOR_RGB2BGR))[1].tofile(str(path))


class Reader:
    def __init__(self, helper=True):
        import torch

        # Load model files as plain numbers only, so a bad file cannot run code.
        plain = torch.load
        torch.load = lambda *a, **k: plain(*a, **{**k, "weights_only": True})
        from pipelines.model import AVSR
        from pipelines.data.transforms import VideoTransform

        m = HOME / "models"
        if not (m / "vsr" / "model.pth").exists():
            sys.exit(f"The lip reading model is missing: {m / 'vsr' / 'model.pth'}. Run setup.py again.")
        lm = helper and (m / "lm" / "model.pth").exists()
        self.torch = torch
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
        self.model = AVSR("video", str(m / "vsr" / "model.pth"), str(m / "vsr" / "model.json"),
                          str(m / "lm" / "model.pth") if lm else None,
                          str(m / "lm" / "model.json") if lm else None,
                          ctc_weight=0.1, lm_weight=0.3 if lm else 0.0, beam_size=40, device=self.device)
        self.prep = VideoTransform(speed_rate=1)

    def __call__(self, crops):
        return self.model.infer(self.prep(self.torch.tensor(crops))).strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("video", type=Path)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--end", type=float)
    ap.add_argument("--face", type=int)
    ap.add_argument("--crop-only", action="store_true", help="find the mouth but do not read it")
    ap.add_argument("--no-helper", action="store_true", help="read without the language model")
    ap.add_argument("--out", type=Path, default=Path("lipread_out"))
    a = ap.parse_args()
    if not a.video.is_file():
        sys.exit(f"File not found: {a.video}")
    if a.end is None:
        with av.open(str(a.video)) as box:
            a.end = box.duration / 1e6 if box.duration else 60.0
    if a.end <= a.start:
        sys.exit("--end must be after --start.")
    from pipelines.detectors.mediapipe.video_process import VideoProcess

    a.out.mkdir(parents=True, exist_ok=True)
    crop, reader = VideoProcess(convert_gray=True), None
    parts = max(1, int(np.ceil((a.end - a.start) / WINDOW)))
    step = (a.end - a.start) / parts
    for n in range(parts):
        s, e = a.start + n * step, a.start + (n + 1) * step
        label = f"[{s:.1f}s to {e:.1f}s]"
        frames = read_frames(a.video, s, e)
        if len(frames) < 10:
            print(label, "SKIPPED: too few frames")
            continue
        tracks = track(find_faces(frames))
        if not tracks:
            print(label, "SKIPPED: no clear face")
            continue
        if a.face and not 1 <= a.face <= len(tracks):
            print(label, f"SKIPPED: face {a.face} not found, only {len(tracks)} here")
            continue
        pick = a.face - 1 if a.face else max(
            range(len(tracks)), key=lambda k: len(tracks[k]) * np.median([b[2] for b, _ in tracks[k].values()]))
        t = tracks[pick]
        lo, hi = min(t), max(t)
        eyes = np.median([np.hypot(*(p[0] - p[1])) for _, p in t.values()])
        try:
            crops = crop(frames[lo:hi + 1], [t[i][1] if i in t else None for i in range(lo, hi + 1)])
        except Exception as err:
            print(label, f"SKIPPED: could not follow the mouth ({err})")
            continue
        check = a.out / f"check_{n + 1:02d}.jpg"
        save_check(frames, tracks, pick, crops, check)
        seen = len(t) / (hi - lo + 1)
        note = f"face {pick + 1} of {len(tracks)}, seen in {seen:.0%} of frames, {eyes:.0f}px between eyes"
        if eyes < 40:
            note += ", SMALL FACE so expect more mistakes"
        if hi - lo + 1 < 0.9 * len(frames):
            note += f", only read {s + lo / FPS:.1f}s to {s + (hi + 1) / FPS:.1f}s"
        if a.crop_only:
            print(label, f"mouth found ({note})", check)
            continue
        reader = reader or Reader(not a.no_helper)
        print(label, reader(crops))
        print("   ", note, "|", check)


if __name__ == "__main__":
    main()
