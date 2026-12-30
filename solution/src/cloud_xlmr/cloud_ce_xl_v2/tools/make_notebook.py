#!/usr/bin/env python3
"""Builds RUN_ME.ipynb (nbformat 4.5 JSON) next to ce_train.py:  python tools/make_notebook.py   (package v2)"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parents[1]

CELLS: list[tuple[str, str]] = []


def md(text: str) -> None:
    CELLS.append(("markdown", text.strip("\n")))


def code(text: str) -> None:
    CELLS.append(("code", text.strip("\n")))


md("""
# cloud_ce_xl_v2: run one account

**Package v2** = the v1 recipe (`FacebookAI/xlm-roberta-large`, tag **xlmr**, trained on one cross-fitting group) with a
wider scored set: v1's 22.4M pairs + 3.94M extra candidate pairs (score-only, never trained on). One model per
account (`MODELS = "xlmr"`; e5 is not needed). About 1.6 h per account on an H200: ~50 min training + ~40 min scoring
of 20.3M pairs + setup.

| account | GPU | set in cell 0 |
|---|---|---|
| 1 | H200 141 GB | `GROUP = "A"` |
| 2 | H200 141 GB | `GROUP = "B"` |
| 3 (standby, only if an H200 run fails) | A100 40 GB | the failed `GROUP`, `MODELS = "xlmr"`, `HOURS_LEFT = 9.5` |

Run the cells **in order, top to bottom**. Every cell is safe to re-run. Cell 6 starts the run in the background, so
it keeps going if the browser or the kernel disconnects. Re-run cell 7 to watch it. When it ends, cell 8 lists the
`results_<model>_<group>.zip` files to download.
""")

md("""
### 0. Parameters
Set `GROUP` (and `HOURS_LEFT` if your credits differ), then run. `WORK` can stay empty when this notebook is next to
`cloud_ce_xl_v2.zip` or inside the unzipped `cloud_ce_xl_v2/` folder.
""")
code(r'''
GROUP = "A"            # "A" on account 1, set "B" on the second account
MODELS = "xlmr"        # xlmr = FacebookAI/xlm-roberta-large (v2 needs only this; "xlmr,e5" adds multilingual-e5-large)
HOURS_LEFT = 4.5       # GPU hours left when you start cell 6 (time guard; 0 = off; standby A100: 9.5)
WORK = ""              # absolute path of the unzipped package; "" = this notebook's folder or ./cloud_ce_xl_v2
PKG = "cloud_ce_xl_v2"  # package / zip name

import os, sys, json, time, shutil, hashlib, subprocess, zipfile, re
from pathlib import Path

NB_DIR = globals().get("NB_DIR") or os.getcwd()          # the notebook's own folder (kept when re-run)
os.chdir(NB_DIR)
assert GROUP in ("A", "B"), "GROUP must be 'A' or 'B'"
MODELS = ",".join(m.strip() for m in MODELS.split(",") if m.strip())


def _find_work() -> Path:
    if WORK:
        return Path(WORK).expanduser().resolve()
    for c in (Path(NB_DIR), Path(NB_DIR) / PKG):
        if (c / "ce_train.py").exists() and not (c / ".unzip_incomplete").exists():
            return c.resolve()
    return (Path(NB_DIR) / PKG).resolve()                 # cell 1 unzips cloud_ce_xl_v2.zip here


WORK_DIR = _find_work()
os.environ.setdefault("HF_HOME", str(WORK_DIR / "hf_cache"))   # model cache on the same disk as the run
BASH = shutil.which("bash") or "/bin/bash"
LOG = WORK_DIR / "logs" / f"run_{GROUP}.log"
PIDF = WORK_DIR / "logs" / f"run_{GROUP}.pid"


def sh(cmd, cwd=None, env=None):
    """Run a command, stream its output here, return the exit code."""
    cmd = [str(c) for c in cmd]
    print("$", " ".join(cmd), flush=True)
    p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                         bufsize=1, errors="replace")
    for line in p.stdout:
        print(line, end="", flush=True)
    return p.wait()


def run_env() -> dict:
    env = dict(os.environ)
    env.update(PYTHON=sys.executable, HF_HOME=os.environ["HF_HOME"], HOURS_LEFT=str(HOURS_LEFT),
               PYTHONUNBUFFERED="1")
    return env


def run_alive():
    """(alive, pid) of the run started by cell 6 (reads logs/run_<GROUP>.pid; never sends signals)."""
    if not PIDF.exists():
        return False, None
    pid = int(PIDF.read_text().strip() or 0)
    if Path("/proc").exists():
        try:
            return b"run_account" in Path(f"/proc/{pid}/cmdline").read_bytes(), pid
        except OSError:
            return False, pid
    if os.name == "nt":   # local testing on Windows
        r = subprocess.run(["tasklist", "/FI", f"PID eq {pid}", "/NH"], capture_output=True, text=True)
        return str(pid) in r.stdout, pid
    r = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True)
    return "run_account" in r.stdout, pid


print(f"GROUP {GROUP} | MODELS {MODELS} | HOURS_LEFT {HOURS_LEFT}")
print(f"notebook folder {NB_DIR}\npackage {WORK_DIR} (unzipped: {(WORK_DIR / 'ce_train.py').exists()})")
print(f"HF_HOME {os.environ['HF_HOME']} | python {sys.executable} | bash {BASH}")
''')

md("""
### 1. Unzip the package
Needed only when this notebook sits next to `cloud_ce_xl_v2.zip` (upload both files to the same folder). It uses Python's
`zipfile` and skips the work when the folder is already complete.
""")
code(r'''
def _unzip(zp: Path, dest: Path) -> None:
    flag = dest / ".unzip_incomplete"
    dest.mkdir(parents=True, exist_ok=True)
    flag.write_text("extraction started")
    with zipfile.ZipFile(zp) as z:
        infos = z.infolist()
        total = sum(i.file_size for i in infos)
        done = 0
        for i in infos:
            parts = Path(i.filename).parts
            if not parts or parts[0] != PKG or ".." in parts or Path(i.filename).is_absolute():
                raise ValueError(f"unexpected member {i.filename}")
            target = dest.joinpath(*parts[1:])
            if i.is_dir():
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with z.open(i) as src, open(target, "wb") as out:      # CRC is checked while reading
                shutil.copyfileobj(src, out, 1 << 24)
            done += i.file_size
            if i.file_size > 50e6:
                print(f"  {i.filename} ({i.file_size / 1e6:,.0f} MB)  {done / total:.0%}", flush=True)
    for s in dest.rglob("*.sh"):
        s.chmod(0o755)
    flag.unlink()


if (WORK_DIR / "ce_train.py").exists() and not (WORK_DIR / ".unzip_incomplete").exists():
    print(f"package already unzipped in {WORK_DIR}")
else:
    cands = [p / f"{PKG}.zip" for p in (Path(NB_DIR), WORK_DIR.parent, Path(NB_DIR).parent)]
    zp = next((p for p in cands if p.exists()), None)
    if zp is None:
        raise FileNotFoundError(f"{PKG}.zip not found: upload it next to this notebook, or set WORK in cell 0")
    print(f"unzipping {zp} ({zp.stat().st_size / 1e9:.2f} GB) -> {WORK_DIR}")
    _unzip(zp, WORK_DIR)
os.chdir(WORK_DIR)
man = json.loads((WORK_DIR / "data" / "manifest.json").read_text())
bad = [n for n, i in man["files"].items()
       if not (WORK_DIR / "data" / n).exists() or (WORK_DIR / "data" / n).stat().st_size != i["bytes"]]
print(f"data: {len(man['files']) - len(bad)}/{len(man['files'])} files match manifest.json ({man['pairs']:,} pairs, "
      f"package v{man.get('version', 1)}, {man.get('extra', {}).get('rows', 0):,} score-only extras)"
      + (f"; BAD: {bad} -> delete {WORK_DIR} and re-run this cell" if bad else " -> OK"))
print("working folder:", os.getcwd())
''')

md("""
### 2. GPU and disk check
Shows `nvidia-smi` and what torch sees, and checks that at least 60 GB of disk is free. One model needs about 20 GB:
a 6.7 GB checkpoint and its temporary copy while training, 2.2 GB of weights, the model download and the scores.
torch runs in a subprocess, so this kernel never holds GPU memory.
""")
code(r'''
if shutil.which("nvidia-smi"):
    sh(["nvidia-smi"])
else:
    print("nvidia-smi not found (no NVIDIA driver visible?)")
sh([sys.executable, "-c", (
    "import torch\n"
    "print('torch', torch.__version__, '| CUDA build', torch.version.cuda, '| cuda available', torch.cuda.is_available())\n"
    "for i in range(torch.cuda.device_count()):\n"
    "    p = torch.cuda.get_device_properties(i)\n"
    "    print(f'  GPU {i}: {p.name}, {p.total_memory / 1e9:.0f} GB, bf16 {torch.cuda.is_bf16_supported()}')\n")])
for label, path in (("package", WORK_DIR), ("HF_HOME", Path(os.environ["HF_HOME"]).parent)):
    free = shutil.disk_usage(path).free / 1e9
    print(f"free disk for {label} ({path}): {free:.0f} GB ->",
          "OK" if free >= 60 else "WARNING: under 60 GB; put the package on a bigger volume (WORK in cell 0)")
if Path("/proc/meminfo").exists():
    mem = dict(l.split(":", 1) for l in Path("/proc/meminfo").read_text().splitlines() if ":" in l)
    print(f"RAM: {int(mem['MemTotal'].split()[0]) / 1e6:.0f} GB total, {int(mem['MemAvailable'].split()[0]) / 1e6:.0f} "
          f"GB available (need ~40 GB); CPUs: {os.cpu_count()}")
''')

md("""
### 3. Setup
Installs the pinned packages from `requirements.txt` into this kernel's Python. A working CUDA torch (>= 2.4) is kept
as it is. If the pins do not install (for example on Python 3.10), it retries with lower version bounds. Prints the
versions. Takes 1 to 3 minutes.
""")
code(r'''
rc = sh([sys.executable, "tools/setup_env.py"], cwd=WORK_DIR)
print("\ncell 3 finished: packages ready" if rc == 0 else "\nSETUP FAILED: read the messages above")
''')

md("""
### 4. Model download (optional)
Downloads about 2.2 GB per model into `HF_HOME`, with a progress bar. The run also downloads the model on first use,
so you can skip this cell. It is quick to re-run once the files are cached.
""")
code(r'''
KEYS = {"xlmr": "FacebookAI/xlm-roberta-large", "e5": "intfloat/multilingual-e5-large",
        "xlmr-base": "FacebookAI/xlm-roberta-base"}
if os.environ.get("HF_HUB_OFFLINE") == "1":
    print("note: HF_HUB_OFFLINE=1 is set, only cached files can be used")
from huggingface_hub import snapshot_download
for k in MODELS.split(","):
    name = os.environ.get("MODEL_" + k.upper().replace("-", "_"), KEYS.get(k, k))
    if Path(name).exists():
        print(f"{k}: local folder {name}")
        continue
    t = time.time()
    p = snapshot_download(name, cache_dir=str(Path(os.environ["HF_HOME"]) / "hub"),
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
    size = sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())
    print(f"{k}: {name} ready, {size / 1e9:.2f} GB in {p} ({time.time() - t:.0f} s)")
''')

md("""
### 5. Data and package sanity check (a few minutes)
Runs `run_account.sh <GROUP> --check-only`, which calls `ce_train.py check` for each model. The check:

- verifies the data files against the manifest;
- verifies that the pair tokenization matches the tokenizer itself;
- runs a 20-step training benchmark and a scoring benchmark with the GPU presets;
- prints the **ETA** for this account.

The result is saved in `runs/<model>/check.json` and reused by the run.
""")
code(r'''
alive, pid = run_alive()
if alive:
    print(f"the run is already active (pid {pid}); checks are part of it: see cell 7")
else:
    rc = sh([BASH, "run_account.sh", GROUP, "--models", MODELS, "--check-only"], cwd=WORK_DIR, env=run_env())
    if rc == 0:
        print("\nCHECKS OK: go to cell 6")
    else:
        print("\nCHECK NOT CLEAN: read the 'CHECK-ONLY finished:' line above.\n"
              "  - '...:check-failed'              -> fix before cell 6 (setup/data/model problem).\n"
              "  - '...:WOULD-BE-SHORTENED-to-N-steps' -> the GPU is slower than planned; you may still run cell 6\n"
              "    (training is shortened to fit HOURS_LEFT), or raise HOURS_LEFT in cell 0 if you have more time.\n"
              "  - '...:WOULD-BE-SKIPPED'          -> not enough time for that model: set MODELS to fewer models\n"
              "    (e.g. 'xlmr') or raise HOURS_LEFT in cell 0, then re-run cells 0 and 5.")
''')

md("""
### 6. START the run (detached)
Starts `bash run_account.sh <GROUP> --models <MODELS>` as its own session, with output in `logs/run_<GROUP>.log`.
Closing the browser or restarting the kernel does not stop it. If the run is already active, this cell only says so.
If the run was interrupted (crash, box restart), re-running this cell **resumes** it: finished models and splits are
skipped, and training continues from its last checkpoint (at most 10 minutes are lost).
""")
code(r'''
(WORK_DIR / "logs").mkdir(exist_ok=True)
alive, pid = run_alive()
if alive:
    print(f"already running (pid {pid}): watch it with cell 7")
else:
    with open(LOG, "a") as out:
        out.write(f"\n##### started from RUN_ME.ipynb {time.strftime('%Y-%m-%d %H:%M:%S')}: bash run_account.sh "
                  f"{GROUP} --models {MODELS} (HOURS_LEFT={HOURS_LEFT})\n")
        out.flush()
        proc = subprocess.Popen([BASH, "run_account.sh", GROUP, "--models", MODELS], cwd=WORK_DIR, env=run_env(),
                                stdout=out, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL,
                                start_new_session=True, close_fds=True)
    PIDF.write_text(str(proc.pid))
    time.sleep(8)
    print(f"started pid {proc.pid}; log {LOG}\n")
    print("".join(LOG.read_text(errors="replace").splitlines(True)[-12:]))
''')

md("""
### 7. Monitor (re-run any time)
Shows whether the run is alive, the current model, stage, progress and ETA (parsed from the log), the last held-out
evaluation, GPU utilization, and the last 25 log lines.
""")
code(r'''
alive, pid = run_alive()
txt = LOG.read_text(errors="replace") if LOG.exists() else ""
cur = txt.rsplit("##### started", 1)[-1]          # the latest start only
lines = cur.splitlines()
print(f"run {GROUP}: {'RUNNING (pid %s)' % pid if alive else 'NOT RUNNING'}   now {time.strftime('%H:%M:%S')}")
stages = [l.split() for l in lines if l.startswith("=== STAGE ")]
if stages:
    _, _, tag, g, stage, ts = stages[-1][:6]
    print(f"current: model {tag}, group {g}, stage {stage} since {time.strftime('%H:%M', time.localtime(int(ts)))} "
          f"({(time.time() - int(ts)) / 60:.0f} min)")
    done_models = [s[2] for s in stages if s[4] == "done"]
    if done_models:
        print("finished models:", ", ".join(done_models))
for l in [l for l in lines if " ETA [" in l][-2:]:
    print(l.split("] ", 1)[-1])
tr = [re.search(r"\[(\S+)\] step (\d+)/(\d+) .*? (\d+) pairs/s .*?eta (\d+) min", l) for l in lines]
tr = [m for m in tr if m]
sc = [re.search(r"\[(\S+)\] (\w+) part (\d+)/(\d+): .*? (\d+) pairs/s, score ([\d,]+)/([\d,]+) eta (\d+) min", l)
      for l in lines]
sc = [m for m in sc if m]
if stages and stage == "train" and tr:
    m = tr[-1]
    a, b = int(m[2]), int(m[3])
    print(f"training {m[1]}: step {a:,}/{b:,} ({a / b:.0%}) at {m[4]} pairs/s, ETA {m[5]} min "
          f"(~{time.strftime('%H:%M', time.localtime(time.time() + 60 * int(m[5])))})")
if stages and stage == "score" and sc:
    m = sc[-1]
    n, t = int(m[6].replace(",", "")), int(m[7].replace(",", ""))
    print(f"scoring {m[1]}: split {m[2]} part {m[3]}/{m[4]}, {n:,}/{t:,} pairs ({n / max(t, 1):.0%}) at {m[5]} pairs/s, "
          f"ETA {m[8]} min")
ev = [l for l in lines if "] eval step " in l]
if ev:
    print("last eval:", ev[-1].split("] ", 1)[-1][:260])
for l in lines:
    if l.startswith("BRING BACK:") or l.startswith("INCOMPLETE") or "ERROR" in l:
        print(l)
if not alive and lines and not any(l.startswith("BRING BACK:") for l in lines):
    print("the run stopped before finishing: re-run cell 6 to resume it")
if shutil.which("nvidia-smi"):
    r = subprocess.run(["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw",
                        "--format=csv,noheader"], capture_output=True, text=True)
    print("GPU:", r.stdout.strip())
print("\n--- last 25 log lines ---")
print("\n".join(txt.splitlines()[-25:]))
''')

md("""
### 8. Results: the files to bring back
Lists `results_<model>_<group>.zip` with size, sha256 and completeness. Each zip is written as soon as its model is
finished, so a partial run still returns the finished model. Download them with the links, or right-click in the
Jupyter file browser and choose Download.

Locally, put them in `data_cache/cexl/t01/incoming/` and run `python -m src.v1.cexl_import_v2`.
""")
code(r'''
zips = sorted(WORK_DIR.glob("results_*_*.zip"))
if not zips:
    print("no results yet (the first zip appears when the first model has finished scoring)")
sums = []
for z in zips:
    h = hashlib.sha256()
    with open(z, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    try:
        with zipfile.ZipFile(z) as f:
            info = json.loads(f.read(next(n for n in f.namelist() if re.search(r"/results_[AB]+\.json$", n))))
        state = "COMPLETE" if info.get("complete") else f"INCOMPLETE (missing {info.get('missing')})"
    except Exception as e:  # noqa: BLE001
        state = f"unreadable ({e})"
    sums.append(f"{h.hexdigest()}  {z.name}")
    print(f"{z.name}: {z.stat().st_size / 1e6:,.1f} MB  {state}\n   sha256 {h.hexdigest()}")
if sums:
    (WORK_DIR / f"results_SHA256_{GROUP}.txt").write_text("\n".join(sums) + "\n")
    print(f"\nbring back: {', '.join(z.name for z in zips)}  (sha256 list in results_SHA256_{GROUP}.txt)")
    print("locally: put them into data_cache/cexl/t01/incoming/ then run  python -m src.v1.cexl_import_v2")
    try:
        from IPython.display import FileLink, display
        for z in zips:
            display(FileLink(os.path.relpath(z, NB_DIR)))
    except ImportError:
        pass
''')

md("""
### 9. Recovery and the standby A100
**Crash or restart on the same box:** re-run cells 0, 1 and 6. The run resumes: finished steps are skipped, training
continues from `runs/<model>/model_<G>/ckpt/last.pt` (written every 10 minutes), and scoring continues from its last
1M-pair part.

**An H200 box fails for good. Run the missing (model, group) job on the standby A100 40 GB:**
1. If the failed box is still reachable, set `ACTION = "handover"`, `H_MODEL` and `H_GROUP` below and run this cell
   there. It writes `handover_<model>_<group>.zip` (checkpoint, best weights and finished score parts, up to about
   9 GB). Download it.
2. On the A100, upload `cloud_ce_xl_v2.zip`, this notebook and the handover zip (if you have one) to one folder. In
   cell 0 set `GROUP` = the failed group, `MODELS = "xlmr"` and `HOURS_LEFT = 9.5`. Run
   cells 0 to 4.
3. If you have a handover zip, set `ACTION = "restore"` below and run this cell. Then run cells 5 and 6.
   - The run detects the 40 GB GPU and uses `--batch 64 --grad-accum 2` (the same effective batch of 128, so the H200
     checkpoint resumes exactly where it stopped) and a scoring batch of 512.
   - Without a handover zip, the job starts from zero: about 3.5 h for one (model, group) job on the A100.

Manual commands: `bash run_account.sh B --models xlmr` (one job) or
`TRAIN_ARGS="--batch 32 --grad-accum 4" bash run_account.sh A` (even smaller micro-batches, same effective batch).
""")
code(r'''
ACTION = ""            # "" = status only | "handover" = pack a job for another box | "restore" = unpack a handover zip
H_MODEL = "xlmr"       # the (model, group) job to hand over / restore
H_GROUP = GROUP


def job_status(tag, g):
    m = WORK_DIR / "runs" / tag / f"model_{g}"
    s = WORK_DIR / "runs" / tag / "scores"
    if (m / "DONE").exists():
        train = "training DONE"
    elif (m / "ckpt" / "last.json").exists():
        st = json.loads((m / "ckpt" / "last.json").read_text())
        train = f"training at step {st['step']:,}/{st.get('total', 0):,} (checkpoint {st.get('time')})"
    else:
        train = "training not started"
    have = [sp for sp in ("oof", "val", "test", "synval") if (s / f"scores_{g}_{sp}.parquet").exists()]
    return f"{tag}/{g}: {train}; scored splits {have or 'none'}"


def handover(tag, g) -> Path:
    base = WORK_DIR / "runs" / tag
    files = [p for p in (base / f"model_{g}").rglob("*") if p.is_file() and not p.name.endswith(".tmp")]
    if (base / "scores").exists():
        files += [p for p in (base / "scores").glob(f"*_{g}_*") if p.is_file()]
        files += [p for p in (base / "scores" / "parts").glob(f"{g}_*/*.parquet")]
    dst = WORK_DIR / f"handover_{tag}_{g}.zip"
    with zipfile.ZipFile(str(dst) + ".tmp", "w", zipfile.ZIP_STORED) as z:
        for p in files:
            z.write(p, p.relative_to(WORK_DIR).as_posix())
    os.replace(str(dst) + ".tmp", dst)
    print(f"wrote {dst} ({dst.stat().st_size / 1e9:.2f} GB, {len(files)} files): download it and upload it next to "
          f"the notebook on the standby box")
    return dst


def restore(tag, g):
    cands = [d / f"handover_{tag}_{g}.zip" for d in (WORK_DIR, Path(NB_DIR))]
    zp = next((p for p in cands if p.exists()), None)
    if zp is None:
        print(f"no handover_{tag}_{g}.zip in {WORK_DIR} or {NB_DIR}")
        return
    with zipfile.ZipFile(zp) as z:
        for n in z.namelist():
            parts = Path(n).parts
            if parts[:2] != ("runs", tag) or ".." in parts:
                raise ValueError(f"unexpected member {n}")
        z.extractall(WORK_DIR)
    print(f"restored {zp.name} into {WORK_DIR / 'runs' / tag}; now run cells 5 and 6 (GROUP={g}, MODELS={tag})")


for tag in MODELS.split(","):
    print(job_status(tag, GROUP))
if ACTION == "handover":
    handover(H_MODEL, H_GROUP)
elif ACTION == "restore":
    restore(H_MODEL, H_GROUP)
    print(job_status(H_MODEL, H_GROUP))
elif ACTION:
    print("ACTION must be '', 'handover' or 'restore'")
''')


def build() -> dict:
    cells = []
    for i, (kind, src) in enumerate(CELLS):
        lines = src.splitlines(True)
        c = {"cell_type": kind, "id": f"cell-{i:02d}", "metadata": {}, "source": lines}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        cells.append(c)
    return {"cells": cells, "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python"}}, "nbformat": 4, "nbformat_minor": 5}


if __name__ == "__main__":
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE / "RUN_ME.ipynb"
    nb = build()
    out.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {out}: {len(nb['cells'])} cells ({sum(c['cell_type'] == 'code' for c in nb['cells'])} code)")
