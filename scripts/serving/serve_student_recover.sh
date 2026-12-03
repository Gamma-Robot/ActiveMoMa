#!/usr/bin/env bash
# The student server of the collection of failure states: serve_student_r2.sh with several backends (serve_pool.py with
# hf_server_sample.py as each): greedy requests are the student's own calls, sampled ones its samples at failure states.
# Skips a session that exists; waits until /v1/models lists the model and /health says it samples.
#   MODEL=<name> ADAPTER=<checkpoint> PORT=<port> BACKENDS="<port>:<gpu> ..." bash scripts/serving/serve_student_recover.sh
set -euo pipefail
cd /workspace/ActiveMoMa
: "${MODEL:?MODEL}" "${ADAPTER:?ADAPTER}" "${BACKENDS:?BACKENDS (port:gpu ...)}"
PORT=${PORT:-8190}
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY ALL_PROXY all_proxy
export no_proxy='*' NO_PROXY='*'
S=activemoma_pool$PORT
if tmux has-session -t "=$S" 2>/dev/null; then echo "$S exists"; exit 0; fi
flags=""
for pair in $BACKENDS; do
    port=${pair%%:*}
    code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:$port/health || true)
    [ "$code" = 000 ] || { echo "port $port answers already ($code)"; exit 1; }
    flags="$flags --backend $pair"
done
code=$(curl -s -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:$PORT/health || true)
[ "$code" = 000 ] || { echo "port $PORT answers already ($code)"; exit 1; }
R=scripts/serving
L=/data/activemoma/logs/recover
mkdir -p $L
tmux new-session -d -s $S -e DISABLE_AUTO_UPDATE=true "cd /workspace/ActiveMoMa && python3 \
scripts/serving/serve_pool.py --port $PORT --model $MODEL --adapter $ADAPTER $flags --rss-limit-gib 48 \
--log-dir $L --command '.venv-train/bin/python {capped} {share} $R/hf_server_sample.py' \
>> $L/pool${PORT}_${MODEL}.log 2>&1"
for i in $(seq 1 90); do
    if curl -s --max-time 3 http://127.0.0.1:$PORT/v1/models | grep -q "\"$MODEL\"" &&
        curl -s --max-time 3 http://127.0.0.1:$PORT/health | grep -q '"sampling": *true'; then
        echo "$S: $MODEL on $PORT (backends $BACKENDS), greedy and sampling"
        exit 0
    fi
    sleep 10
done
echo "$S did not come up in 15 minutes ($L/pool${PORT}_${MODEL}.log)"
exit 1
