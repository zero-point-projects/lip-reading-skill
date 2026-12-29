# /// script
# requires-python = ">=3.10"
# ///
"""One-time setup for the lip reading skill: about 1.2 GB of downloads.

Fetches the researchers' code from their own GitHub page, the model files from
Hugging Face and Google's face finder, then checks every model file's fingerprint.
Safe to run again: it keeps finished files and only fetches what is missing.
Everything goes in ~/.lip-reading (or the folder named in LIP_READING_HOME).
"""
import hashlib
import io
import os
import shutil
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HOME = Path(os.environ.get("LIP_READING_HOME") or Path.home() / ".lip-reading")
COMMIT = "5e1405db0ae816509fb312f9a578724c2e0de0c7"
ENGINE = f"https://codeload.github.com/mpc001/Visual_Speech_Recognition_for_Multiple_Languages/zip/{COMMIT}"
HF = "https://huggingface.co/willwade"
FILES = [  # where it goes, link, SHA-256
    ("models/vsr/model.json", f"{HF}/LRS3_V_WER19.1/resolve/main/model.json", "e062e8c58579f54cb51087e639e674781189809905db4162efe0fe1325356d4f"),
    ("models/vsr/model.pth", f"{HF}/LRS3_V_WER19.1/resolve/main/model.pth",
     "e740cef369abeabd0ba2c18e37a0661342e1d94d432d6caa77755a11821d8fe3"),
    ("models/lm/model.json", f"{HF}/lm_en_subword/resolve/main/model.json", "6e2d2004e4066af3e5a3d74c53b0d648fd53904da07178671d1cbe28a206d548"),
    ("models/lm/model.pth", f"{HF}/lm_en_subword/resolve/main/model.pth",
     "c75aa39020dec98f432c8689b145d3f4cc407d4daa90a0c64202386c34f83c18"),
    ("models/blaze_face_short_range.tflite",
     "https://storage.googleapis.com/mediapipe-models/face_detector/blaze_face_short_range/float16/1/"
     "blaze_face_short_range.tflite", "b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f"),
]


def fingerprint(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def fetch(url, dest, tries=30):
    """Download to dest, carrying on from where it stopped if the connection drops."""
    for n in range(tries):
        have = dest.stat().st_size if dest.exists() else 0
        req = urllib.request.Request(url, headers={"User-Agent": "lip-reading-setup"})
        if have:
            req.add_header("Range", f"bytes={have}-")
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                resumed = r.status == 206
                left = r.headers.get("Content-Length")
                got = 0
                with open(dest, "ab" if resumed else "wb") as f:
                    while block := r.read(1 << 20):
                        f.write(block)
                        got += len(block)
                if left is None or got >= int(left):
                    return
        except urllib.error.HTTPError as err:
            if err.code == 416:  # already have all of it
                return
            if err.code in (401, 403, 404):
                sys.exit(f"Could not download {url}: {err}")
        except OSError:
            pass
        time.sleep(2)
    sys.exit(f"The download kept dropping: {url}\nRun setup again to carry on from here.")


def main():
    HOME.mkdir(parents=True, exist_ok=True)
    print(f"Setting up in {HOME}")
    print("The model and the researchers' code are for NON-COMMERCIAL use only.\n")
    if not (HOME / "engine" / "LICENSE").exists():
        print("Getting the researchers' code")
        part, new = HOME / "engine.zip.part", HOME / "engine.new"
        part.unlink(missing_ok=True)
        fetch(ENGINE, part)
        shutil.rmtree(new, ignore_errors=True)
        with zipfile.ZipFile(io.BytesIO(part.read_bytes())) as z:
            for name in z.namelist():
                bits = name.split("/")[1:]
                keep = bits and (bits[0] in ("espnet", "pipelines") or bits in (["LICENSE"], ["README.md"]))
                if not keep or name.endswith("/") or ".." in bits or "noise" in bits:
                    continue
                out = new.joinpath(*bits)
                out.parent.mkdir(parents=True, exist_ok=True)
                out.write_bytes(z.read(name))
        shutil.rmtree(HOME / "engine", ignore_errors=True)
        new.rename(HOME / "engine")
        part.unlink()
    for where, url, want in FILES:
        dest = HOME / where
        if dest.exists() and fingerprint(dest) == want:
            print(f"Already have {where}")
            continue
        print(f"Getting {where}", flush=True)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_name(dest.name + ".part")
        fetch(url, part)
        if fingerprint(part) != want:
            part.unlink()
            sys.exit(f"{where} did not match its fingerprint, so it was thrown away. Do not use a copy that fails this.")
        part.replace(dest)
    print("\nReady. The first lip reading run also installs PyTorch, which is a few GB.")


if __name__ == "__main__":
    main()
