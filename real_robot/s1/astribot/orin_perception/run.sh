#!/usr/bin/env bash
# SAM3 and Contact-GraspNet on the Astribot S1's Orin. Everything lives under /home/astribot/activemoma:
#   venv     /home/astribot/activemoma/venvs/perception (Jetson torch 2.8.0 + torchvision 0.23.0 for JetPack 6 / CUDA 12.6)
#   code     /home/astribot/activemoma/perception/activemoma (ActiveMoMa's two server scripts and graspnet_utils, so they match the
#            decision loop's clients), third_party/contact_graspnet_pytorch, sources/sam3 (installed editable)
#   weights  cache/hf (facebook/sam3, copied from the 5880; offline), the GraspNet checkpoint inside its source tree
#   stubs/   decord stand-in: no aarch64 wheel, and the image-only server never reads a video
# Ports 8134 (SAM3) and 8135 (GraspNet) on 127.0.0.1. Others on this machine use 8114/8115 and
# 8124/8125, so ours moved off
# 8124/8125 and start refuses a port someone else holds. The 5090 reaches them through
# `ssh -N -L 8114:127.0.0.1:8134 -L 8115:127.0.0.1:8135 astribot`, so the clients keep their default addresses. Start
# them only for a test or a run, and stop them afterwards (shared robot computer).
#   bash /home/astribot/activemoma/perception/run.sh start|stop|status
set -uo pipefail
B=/home/astribot/activemoma/perception
P=/home/astribot/activemoma/venvs/perception/bin/python
mkdir -p "$B/logs"
export PYTHONPATH="$B:$B/stubs" HF_HOME="$B/cache/hf" HF_HUB_OFFLINE=1 XDG_CACHE_HOME="$B/cache" \
    TORCH_HOME="$B/cache/torch" CUDA_CACHE_PATH="$B/cache/nv" TRITON_CACHE_DIR="$B/cache/triton" \
    PIP_CACHE_DIR="$B/cache/pip" TMPDIR="$B/cache/tmp" no_proxy='*' NO_PROXY='*'
mkdir -p "$TMPDIR"

up() { curl -s -o /dev/null -w '%{http_code}' --max-time 3 "http://127.0.0.1:$1/health" 2>/dev/null; }
holder() { ss -ltnpH "sport = :$1" 2>/dev/null | grep -o 'pid=[0-9]*' | head -1 | cut -d= -f2; }  # pid listening on a port
# The pid in logs/<name>.pid if that process is still our server: after a reboot or a crash the number can belong to
# anyone's process on this shared account, so never trust the file alone.
ours() {
  local pid module
  pid=$(cat "$B/logs/$1.pid" 2>/dev/null) || return 0
  module=$([ "$1" = sam3 ] && echo launch_sam3_server || echo launch_contact_graspnet_server)
  { tr '\0' ' ' < "/proc/$pid/cmdline"; } 2>/dev/null | grep -q -- "$P -m activemoma.serving.$module" && echo "$pid"
}

case "${1:-status}" in
  start)
    cd "$B"
    for spec in "sam3:activemoma.serving.launch_sam3_server:8134" "graspnet:activemoma.serving.launch_contact_graspnet_server:8135"; do
      IFS=: read -r name module port <<< "$spec"
      if [ -n "$(ours "$name")" ]; then echo "$name: already running"; continue; fi
      if [ -n "$(ss -ltnH "sport = :$port" 2>/dev/null)" ]; then  # someone else's: the tunnel would reach their server
        pid=$(holder "$port")
        echo "$name: NOT started, port $port is held by pid ${pid:-?}: $(tr '\0' ' ' < "/proc/${pid:-0}/cmdline" 2>/dev/null | cut -c1-120)"
        continue
      fi
      setsid nohup "$P" -m "$module" --device cuda --port "$port" --host 127.0.0.1 >> "logs/$name.log" 2>&1 < /dev/null &
      echo $! > "logs/$name.pid"
      echo "$name: started (pid $!, port $port)"
    done
    ;;
  stop)
    for name in sam3 graspnet; do
      pid=$(ours "$name")
      if [ -n "$pid" ]; then
        kill -- -"$pid" 2>/dev/null || kill "$pid"
        echo "$name: stopped"
      else
        echo "$name: not running"
      fi
      rm -f "$B/logs/$name.pid"
    done
    ;;
  status)
    # the servers answer /health with 404 once they listen
    for spec in sam3:8134 graspnet:8135; do
      IFS=: read -r name port <<< "$spec"
      pid=$(holder "$port"); ours=$(ours "$name")
      if [ -z "$pid" ]; then
        if [ -n "$ours" ]; then echo "$name: loading (pid $ours)"; else echo "$name: not running"; fi
      elif [ "$pid" != "$ours" ]; then echo "$name: port $port is held by someone else (pid $pid)"
      elif [ "$(up "$port")" = 404 ]; then echo "$name: up on $port (pid $pid)"
      else echo "$name: pid $pid listens on $port but does not answer yet"; fi
    done
    ;;
  *) echo "usage: $0 start|stop|status"; exit 2;;
esac
