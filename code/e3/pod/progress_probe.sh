#!/bin/bash
# Where is a running harness? (job 1 predates the progress lines) py-spy dump of its stack with
# locals: which condition and chunk run_condition is on. Read-only; does not stop the process.
[ -x /root/pyspy/bin/py-spy ] || pip3 install -q --target /root/pyspy py-spy 2>&1 | tail -1
PID=$(pgrep -f "code/e3/harness.py" | head -1)
echo "pid $PID"
/root/pyspy/bin/py-spy dump --pid "$PID" --locals 2>&1 | grep -A40 "run_condition" | grep -E "run_condition|cond |cond:|bi |bi:|chunks|^ *[a-z_]+ ?[:=]" | head -20
