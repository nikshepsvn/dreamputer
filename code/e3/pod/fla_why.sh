#!/bin/bash
# Why does transformers not pick fla up? Import the exact path it tries and show the error.
cd /root/dp
PYTHONPATH=/root/fla_pkgs vendor/QwenPU/.venv/bin/python - <<'EOF'
import importlib, traceback
for mod in ("fla", "fla.ops.gated_delta_rule"):
    try:
        m = importlib.import_module(mod)
        print("ok", mod, [a for a in dir(m) if "gated_delta" in a][:4])
    except Exception:
        print("FAIL", mod)
        traceback.print_exc(limit=3)
EOF
ls /root/fla_pkgs | head -20
