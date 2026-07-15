"""One-command asset fetch so a judge can clone-and-run.

Downloads the official handout kit (Kokoro weights + 54 voices + reference clips)
from the organisers' public GitHub release and lays out ./kokoro_assets and
./reference next to this script.

    python download_assets.py

The kit is the same public artifact the assignment shipped:
  https://github.com/divyarajm-plivo/kgp-assignment-2026/releases/download/v1/tts_handout.zip

If the release download fails, the Kokoro model weights alone can still be fetched
automatically from HuggingFace on first synth (hexgrad/Kokoro-82M); the 54 voices
and the reference clips, however, live only in the kit above.
"""
import io
import os
import shutil
import sys
import tempfile
import urllib.request
import zipfile

HERE = os.path.dirname(os.path.abspath(__file__))
URL = ("https://github.com/divyarajm-plivo/kgp-assignment-2026/"
       "releases/download/v1/tts_handout.zip")


def _have_assets():
    ka = os.path.join(HERE, "kokoro_assets")
    ref = os.path.join(HERE, "reference")
    has_model = os.path.isdir(ka) and any(f.endswith(".pth") for f in os.listdir(ka)) \
        and os.path.isdir(os.path.join(ka, "voices"))
    has_ref = os.path.isdir(ref) and any(f.endswith(".wav") for f in os.listdir(ref))
    return has_model, has_ref


def main():
    has_model, has_ref = _have_assets()
    if has_model and has_ref:
        print("assets already present (kokoro_assets/ + reference/) — nothing to do.")
        return

    print(f"downloading kit from {URL} ...")
    try:
        with urllib.request.urlopen(URL) as r:
            data = r.read()
    except Exception as e:
        print(f"ERROR: could not download the kit: {e}", file=sys.stderr)
        print("Fallback: place the handout's kokoro_assets/ and reference/ folders "
              "next to this script manually, or set KOKORO_DIR / REFERENCE_DIR.",
              file=sys.stderr)
        sys.exit(1)

    print(f"downloaded {len(data)/1e6:.0f} MB — extracting ...")
    with tempfile.TemporaryDirectory() as tmp:
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            z.extractall(tmp)
        # locate kokoro_assets / reference anywhere inside the archive
        for want in ("kokoro_assets", "reference"):
            src = None
            for root, dirs, _ in os.walk(tmp):
                if os.path.basename(root) == want:
                    src = root
                    break
            if not src:
                print(f"WARNING: '{want}' not found in archive", file=sys.stderr)
                continue
            dst = os.path.join(HERE, want)
            if os.path.isdir(dst):
                shutil.rmtree(dst)
            shutil.move(src, dst)
            print(f"  installed {want}/")

    has_model, has_ref = _have_assets()
    print(f"done. model+voices={'OK' if has_model else 'MISSING'}  "
          f"reference={'OK' if has_ref else 'MISSING'}")


if __name__ == "__main__":
    main()
