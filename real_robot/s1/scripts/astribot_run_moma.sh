#!/usr/bin/env bash
# One real-robot trial of ActiveMoMa's student on the Astribot S1, run on the 5090
# with the evaluation's model settings: the model served by scripts/astribot_serve_5090.sh, greedy, at most 2048
# tokens per reply, the same environment the evaluation controller set (ACTIVEMOMA_EXTRA_VLM_MODELS so the camera images
# go into the requests, a 600 s model timeout, no proxy). Before it:
#   1. the model:      scripts/astribot_serve_5090.sh > <log> 2>&1 &
#   2. perception:     on the Orin, bash /home/astribot/activemoma/perception/run.sh start
#   3. the links:      ssh -N -L 8114:127.0.0.1:8124 -L 8115:127.0.0.1:8125 -R 19000:127.0.0.1:9000 astribot
#   4. the robot side: on the Orin, source /home/astribot/activemoma/activemoma_robot/env.sh && \
#                      python /home/astribot/activemoma/activemoma_robot/astribot_client.py --backend 127.0.0.1:19000
#   scripts/astribot_run_moma.sh env_configs/real/astribot_moma_cube.yaml [extra launch.py flags]
set -euo pipefail
cd "$(dirname "$0")/.."
CONFIG=${1:?config, e.g. env_configs/real/astribot_moma_cube.yaml}
PY=${ACTIVEMOMA_PY:-/data/activemoma/uv_envs/activemoma-py310/bin/python}
MODEL=${ASTRIBOT_MODEL:-activemoma}  # the student's adapter, as astribot_serve_5090.sh names it
# ASTRIBOT_SERVER_URL, ASTRIBOT_LLM_TIMEOUT_S: another policy's endpoint and wait
export PYTHONPATH="$PWD:$(cd ../.. && pwd)" ACTIVEMOMA_EXTRA_VLM_MODELS="$MODEL" ACTIVEMOMA_LLM_TIMEOUT_S="${ASTRIBOT_LLM_TIMEOUT_S:-600}" ACTIVEMOMA_QUIET_MISSING=1 \
    no_proxy='*' NO_PROXY='*' http_proxy= https_proxy= HTTP_PROXY= HTTPS_PROXY= ALL_PROXY= all_proxy=
# each run its own output folder (the runs of one evening wrote into the same trial folders); OUTPUT_DIR overrides
OUT=${OUTPUT_DIR:-./outputs/astribot/$(basename "$CONFIG" .yaml)_$(date +%Y%m%d_%H%M%S)}
echo "output folder: $OUT"
exec "$PY" activemoma/envs/launch.py --config-path "$CONFIG" --model "$MODEL" --output-dir "$OUT" \
    --server-url "${ASTRIBOT_SERVER_URL:-http://127.0.0.1:8131/v1/chat/completions}" --temperature 0 --max-tokens 2048 \
    "${@:2}"
