#!/bin/bash
# Runs one experiment (python run.py "$EXPERIMENT" $RUN_ARGS) so the container
# can be started detached (docker compose up -d): the full log is captured to
# a file, an hourly email with the complete log is sent while the run is still
# going (so a locked/sleeping PC doesn't leave you without any progress
# visibility), and a final email with a summary is sent once the run finishes
# (success or failure), via scripts/notification/notify_email.py.
#
# EXPERIMENT and RUN_ARGS come from the environment (docker-compose.yml / .env),
# e.g. EXPERIMENT=configs/unet-finetuned/cv.yaml RUN_ARGS="--start-fold 4".
#
# `pipefail` makes $? after the pipeline reflect run.py's real exit code (not
# tee's), since tee itself essentially never fails.
set -o pipefail

if [[ -z "$EXPERIMENT" ]]; then
    echo "Error: set EXPERIMENT to an experiment config, e.g." \
         "EXPERIMENT=configs/unet-finetuned/cv.yaml docker compose up -d (see configs/README.md)."
    exit 1
fi

LOG_PATH="/workspace/training.log"
HOURLY_INTERVAL_SECONDS=3600

# Background loop: every hour, email the complete log as an in-progress update.
# Killed via the trap below once the run finishes (success, failure, or the
# script being interrupted), so it never outlives the training process.
(
    while true; do
        sleep "$HOURLY_INTERVAL_SECONDS"
        python3 scripts/notification/notify_email.py --exit-code 0 --log "$LOG_PATH" \
            --label "IN PROGRESS (hourly update)" --full
    done
) &
HOURLY_PID=$!
trap 'kill "$HOURLY_PID" 2>/dev/null' EXIT

# RUN_ARGS is intentionally unquoted so it can hold several options.
# shellcheck disable=SC2086
python3 run.py "$EXPERIMENT" $RUN_ARGS 2>&1 | tee "$LOG_PATH"
EXIT_CODE=$?

kill "$HOURLY_PID" 2>/dev/null

python3 scripts/notification/notify_email.py --exit-code "$EXIT_CODE" --log "$LOG_PATH"

exit "$EXIT_CODE"
