#!/usr/bin/env bash
# Print how a job's pipeline.sh derives its SfM knobs, so the ones that are
# env-overridable can be told apart from the hard-coded ones.
set -uo pipefail
P=${1:?usage: show_vars.sh <pipeline.sh>}
grep -nE 'SINGLE_CAMERA|SIFT_MAX_SIZE|STRICT_SFM|MIN_REG_RATIO|camera_model|MAPPER_STRICT|MAPPER_LOOSE|MAPPER_FIRST' "$P"
