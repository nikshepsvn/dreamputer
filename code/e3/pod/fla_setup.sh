#!/bin/bash
# Fast DeltaNet kernels for the Qwen stages only: flash-linear-attention (Triton kernels, pure
# Python package) and, if a wheel installs quickly, causal-conv1d, into a separate target dir, so
# the venv stage A is running from is untouched. Used via PYTHONPATH=/root/fla_pkgs.
# Then: which implementation does transformers' Qwen3.5 actually resolve for each function?
cd /root/dp
PY=vendor/QwenPU/.venv/bin/python
mkdir -p /root/fla_pkgs
if [ ! -d /root/fla_pkgs/fla/ops ]; then
  # flash-linear-attention is a thin wrapper; the kernels (fla.ops) are in fla-core
  timeout 300 pip3 install --no-deps --upgrade --target /root/fla_pkgs flash-linear-attention fla-core einops 2>&1 | tail -2
  timeout 300 pip3 install --no-deps --only-binary=:all: --target /root/fla_pkgs causal-conv1d 2>&1 | tail -2
fi
PYTHONPATH=/root/fla_pkgs $PY - <<'EOF'
import inspect
import transformers.models.qwen3_5.modeling_qwen3_5 as Q
for name in ("torch_chunk_gated_delta_rule", "torch_recurrent_gated_delta_rule", "causal_conv1d_fn",
             "causal_conv1d_update"):
    f = getattr(Q, name)
    nl = inspect.getclosurevars(f).nonlocals
    impl = nl.get("implementation")
    print(f"{name}: fast={nl.get('is_new_implementation')} impl={getattr(impl, '__module__', impl)}")
try:
    import fla
    print("fla", getattr(fla, "__version__", "?"))
except Exception as e:
    print("fla import failed:", repr(e))
EOF
echo FLA_DONE
