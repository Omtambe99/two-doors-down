#!/usr/bin/env bash
# Terminal alternative to RUN_ME.ipynb cells 3-4: packages (a working CUDA torch is kept) + model download.
#   bash setup.sh                 # xlmr,e5
#   bash setup.sh xlmr-base       # other keys / HF names
# Uses the current python (activate your venv/conda env first, or set PYTHON=...).  Models go to $HF_HOME
# (default: ./hf_cache next to this script, the same place run_account.sh uses).
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-python3}"
export HF_HOME="${HF_HOME:-$(pwd)/hf_cache}"
"$PY" tools/setup_env.py
"$PY" - "${1:-xlmr,e5}" <<'EOF'
import os, sys, time
from huggingface_hub import snapshot_download
keys = {"xlmr": "FacebookAI/xlm-roberta-large", "e5": "intfloat/multilingual-e5-large",
        "xlmr-base": "FacebookAI/xlm-roberta-base"}
for k in [k for k in sys.argv[1].split(",") if k]:
    name = os.environ.get("MODEL_" + k.upper().replace("-", "_"), keys.get(k, k))
    t = time.time()
    p = snapshot_download(name, cache_dir=os.path.join(os.environ["HF_HOME"], "hub"),
                          allow_patterns=["*.json", "*.safetensors", "*.model", "*.txt"])
    print(f"{k}: {name} -> {p} ({time.time() - t:.0f}s)")
EOF
echo "setup done: next  bash run_account.sh A --check-only   then   mkdir -p logs && nohup bash run_account.sh A > logs/run_A.log 2>&1 &"
