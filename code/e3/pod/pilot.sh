#!/bin/bash
# Stage B pilot: 5 held-out worlds (1000-1004), all conditions, lockstep batch of 5.
rm -f /root/dp/results/e3/run.log /root/dp/results/e3/replay_ref.log
exec bash /root/dp/code/e3/pod/stage_b.sh stageB_pilot 5 5
