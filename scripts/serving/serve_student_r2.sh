#!/usr/bin/env bash
# A student server for the collections: scripts/serving/serve_pool.py with hf_server_sample.py as its backend (through its
# --command option): greedy requests are answered as in the evaluation, sampled ones on request. Skips a session that
# exists; waits until /v1/models lists the model and /health says it samples.
#   GPU=<gpu> MODEL=<name> ADAPTER=<checkpoint> PORT=<port> BACKEND=<backend port> scripts/serving/serve_student_r2.sh
set -euo pipefail
cd /workspace/ActiveMoMa
: "${GPU:?GPU}" "${MODEL:?MODEL}" "${ADAPTER:?ADAPTER}"
PORT=${PORT:-8144} BACKEND=${BACKEND:-8154}
[ -f "$ADAPTER/adapter_model.safetensors" ] || { echo "no adapter at $ADAPTER"; exit 1; }
S=activemoma_pool$PORT
if tmux has-session -t "=$S" 2>/dev/null; then echo "$S exists"; exit 0; fi
for port in $PORT $BACKEND; do
    code=$(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' --max-time 3 http://127.0.0.1:$port/health || true)
    [ "$code" = 000 ] || { echo "port $port answers already ($code)"; exit 1; }
done
R=scripts/serving
tmux new-session -d -s $S -e DISABLE_AUTO_UPDATE=true "cd /workspace/ActiveMoMa && python3 \
scripts/serving/serve_pool.py --port $PORT --model $MODEL --adapter $ADAPTER --backend $BACKEND:$GPU \
--rss-limit-gib 48 --command '.venv-train/bin/python {capped} {share} $R/hf_server_sample.py' \
>> /data/activemoma/logs/pool${PORT}_${MODEL}_round2.log 2>&1"
for i in $(seq 1 60); do
    if curl -s --noproxy '*' --max-time 3 http://127.0.0.1:$PORT/v1/models | grep -q "\"$MODEL\"" &&
        curl -s --noproxy '*' --max-time 3 http://127.0.0.1:$PORT/health | grep -q '"sampling": *true'; then
        echo "$S: $MODEL on $PORT (backend $BACKEND, GPU $GPU), greedy and sampling"
        exit 0
    fi
    sleep 10
done
echo "$S did not come up in 10 minutes (logs/pool${PORT}_${MODEL}_round2.log, logs/hf_server${BACKEND}_${MODEL}.log)"
exit 1
