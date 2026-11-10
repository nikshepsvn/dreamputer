#!/bin/bash
# Two-pass ffmpeg loudnorm: assets/bgm/raw.wav -> assets/bgm/bed.wav at -16 LUFS, true peak -1.5 dBTP.
set -euo pipefail
cd "$(dirname "$0")/.."
stats=$(ffmpeg -hide_banner -nostats -i assets/bgm/raw.wav -af loudnorm=I=-16:TP=-1.5:LRA=11:print_format=json -f null - 2>&1 | sed -n '/^{/,/^}/p')
get() { echo "$stats" | python3 -c "import json,sys; print(json.load(sys.stdin)['$1'])"; }
ffmpeg -hide_banner -y -loglevel error -i assets/bgm/raw.wav -af "loudnorm=I=-16:TP=-1.5:LRA=11:measured_I=$(get input_i):measured_TP=$(get input_tp):measured_LRA=$(get input_lra):measured_thresh=$(get input_thresh):offset=$(get target_offset):linear=true" -ar 44100 assets/bgm/bed.wav
ffmpeg -hide_banner -nostats -i assets/bgm/bed.wav -af ebur128=peak=true -f null - 2>&1 | grep -E "I:|Peak:" | tail -2
