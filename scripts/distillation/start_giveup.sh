#!/usr/bin/env bash
# The Easter-egg replan collection: controller_recover.py's queue of plan_<name>.json (plan_giveup.py) in tmux session
# activemoma_recover_<name>, as start_recover.sh without the teacher. Starts nothing unless this is the plan's machine,
# the student server serves the plan's model and samples, and the plan's SAM 3 and Contact-GraspNet ports answer.
#   NAME=<name> SLOTS='{"1": 2}' scripts/distillation/start_giveup.sh
set -euo pipefail
cd /workspace/ActiveMoMa
R=scripts/distillation
NAME=${NAME:?NAME}
P=$R/plan_$NAME.json
[ -f "$P" ] || { echo "write the plan first: python3 $R/plan_giveup.py --name $NAME ..."; exit 1; }
read -r host model url sam3 grasp < <(python3 -c "
import json
p = json.load(open('$P'))
a = p['jobs'][0]['args']
v = lambda f: a[a.index(f) + 1]
assert p.get('teacher') is False and p.get('entry') == 'run_giveup.sh'
print(p['host'], *(v(f) for f in ('--model', '--server-url', '--sam3-url', '--graspnet-url')))")
here=$(cat /root/.activemoma_host 2>/dev/null || echo unknown)
[ "$here" = "$host" ] || { echo "the plan is for $host, this machine is $here"; exit 1; }
base=${url%/v1/chat/completions}
curl -s --noproxy '*' --max-time 5 "$base/v1/models" | grep -q "\"$model\"" || { echo "$base does not serve $model"; exit 1; }
curl -s --noproxy '*' --max-time 5 "$base/health" | grep -q '"sampling": *true' || { echo "$base does not sample"; exit 1; }
for u in "$sam3" "$grasp"; do
    code=$(curl -s --noproxy '*' -o /dev/null -w '%{http_code}' --max-time 5 "$u/health" || true)
    [ "$code" != 000 ] || { echo "nothing answers at $u"; exit 1; }
done
if [ -n "${SLOTS:-}" ]; then echo "$SLOTS" > $R/slots_$NAME.json; fi
[ -f $R/slots_$NAME.json ] || { echo "give SLOTS='{\"<gpu>\": <n>}'"; exit 1; }
mkdir -p /data/activemoma/logs/recover
S=activemoma_recover_$NAME
if tmux has-session -t "=$S" 2>/dev/null; then echo "$S exists"; exit 0; fi
tmux new-session -d -s $S -e DISABLE_AUTO_UPDATE=true "cd /workspace/ActiveMoMa && python3 $R/controller_recover.py --plan $NAME --slots-file $R/slots_$NAME.json --stagger 180 --max-cores ${MAX_CORES:-100} 2>&1 | tee -a /data/activemoma/logs/recover/controller_$NAME.log"
echo "started $S ($NAME on $host): slots $(cat $R/slots_$NAME.json)"
