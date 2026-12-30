#!/usr/bin/env python3
"""Install what cloud_ce_xl needs into THIS interpreter, without breaking a working CUDA torch; print the versions.

  python tools/setup_env.py            (RUN_ME.ipynb cell 3 and setup.sh call this)

1. torch: kept if it is a CUDA build >= 2.4 (the usual GPU image).  Otherwise torch==2.11.0 is installed from the
   PyTorch CUDA 12.6 index (works with any NVIDIA driver >= 525), falling back to the newest cu126 / PyPI torch.
2. everything else: the tested pins of requirements.txt (Python >= 3.11); if pip cannot satisfy them (e.g. Python 3.10)
   it retries with the lower bounds below, which the code also supports.
Environment: SETUP_DRY_RUN=1 adds --dry-run to every pip call (nothing is installed).
"""
from __future__ import annotations

import os
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]
LOOSE = ["transformers>=4.46,<6", "tokenizers>=0.20", "safetensors>=0.4.3", "huggingface_hub>=0.25",
         "polars>=1.20", "pyarrow>=15", "numpy>=1.26", "scikit-learn>=1.3"]
TORCH_INDEX = "https://download.pytorch.org/whl/cu126"


def run(cmd: list[str]) -> tuple[int, str]:
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1, errors="replace")
    out = []
    for line in p.stdout:
        print(line, end="", flush=True)
        out.append(line)
    return p.wait(), "".join(out)


def pip(args: list[str]) -> bool:
    base = [sys.executable, "-m", "pip", "install", "--disable-pip-version-check", "--no-input"]
    if os.environ.get("SETUP_DRY_RUN") == "1":
        base.append("--dry-run")
    rc, out = run(base + args)
    if rc != 0 and "externally-managed-environment" in out:
        rc, out = run(base + ["--break-system-packages"] + args)
    return rc == 0


def torch_status() -> tuple[str | None, str | None]:
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__, torch.version.cuda)"],
                       capture_output=True, text=True)
    if r.returncode != 0:
        return None, None
    v, c = r.stdout.split()[-2:]
    return v, (None if c == "None" else c)


def version_ge(v: str, want: tuple[int, int]) -> bool:
    try:
        major, minor = (int(x) for x in v.split("+")[0].split(".")[:2])
        return (major, minor) >= want
    except ValueError:
        return False


def main() -> int:
    print(f"python {sys.version.split()[0]} at {sys.executable}", flush=True)
    v, cuda = torch_status()
    if v and cuda and version_ge(v, (2, 4)):
        print(f"torch {v} (CUDA {cuda}) found: kept", flush=True)
    else:
        print(f"torch {'missing' if not v else v + (' CPU-only' if not cuda else ' too old')}: installing a CUDA build",
              flush=True)
        ok = (pip(["torch==2.11.0", "--index-url", TORCH_INDEX]) or pip(["torch>=2.4", "--index-url", TORCH_INDEX])
              or pip(["torch>=2.4"]))
        if not ok:
            print("ERROR: could not install torch", flush=True)
            return 1
    pins = [ln.strip() for ln in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines()
            if ln.strip() and not ln.lstrip().startswith("#") and not ln.lower().startswith("torch")]
    with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False) as f:
        f.write("\n".join(pins) + "\n")
        req = f.name
    ok = pip(["-r", req])
    if not ok:
        print("pinned versions not installable here: retrying with the lower bounds " + " ".join(LOOSE), flush=True)
        ok = pip(LOOSE)
    os.unlink(req)
    if not ok:
        print("ERROR: package installation failed", flush=True)
        return 1
    rc, _ = run([sys.executable, "-c", (
        "import torch, transformers, tokenizers, safetensors, huggingface_hub, polars, pyarrow, numpy, sklearn\n"
        "print('versions: torch', torch.__version__, '| cuda build', torch.version.cuda, '| transformers', "
        "transformers.__version__, '| tokenizers', tokenizers.__version__, '| hub', huggingface_hub.__version__, "
        "'| polars', polars.__version__, '| pyarrow', pyarrow.__version__, '| numpy', numpy.__version__, "
        "'| sklearn', sklearn.__version__)\n"
        "print('GPU:', [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())] or 'none visible')")])
    print("SETUP OK" if rc == 0 else "SETUP FAILED (imports)", flush=True)
    return rc


if __name__ == "__main__":
    sys.exit(main())
