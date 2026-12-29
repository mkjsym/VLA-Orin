#!/usr/bin/env bash
# usage: campaign.sh JOBFILE     job line: tag | server args | server env | suite | ep0 | episodes | client args
# Starts the board server for each distinct (args, env), runs 10 parallel clients, stops only the server it started.
# Results go to ${OUT:-results}/<tag>; episodes already in the output files are skipped.
set -u
. "$(dirname "${BASH_SOURCE[0]}")/common.sh"; need_board
SSH="ssh -o BatchMode=yes -o ConnectTimeout=15 -o ServerAliveInterval=30"; cur=""; OUT="${OUT:-results}"
stop(){ [ -n "$cur" ] && $SSH $ORIN_SSH 'p=$(cat ~/vla/serve.pid 2>/dev/null); [ -n "$p" ] && grep -aq serve.py /proc/$p/cmdline 2>/dev/null && kill $p; sleep 3'; cur=""; }
while IFS='|' read -r tag sargs senv suite ep0 n cargs <&3; do
  tag=$(echo $tag); [ -z "$tag" ] && continue; key="$sargs/$senv"
  if [ "$key" != "$cur" ]; then
    stop; $SSH -f $ORIN_SSH ". ~/vla/env.sh; mkdir -p ~/vla/results; echo \$\$ > ~/vla/serve.pid; exec env BIND=$ORIN_HOST $senv python $REMOTE_TOOLS/serve.py --port $ORIN_PORT $sargs > ~/vla/results/serve_last.log 2>&1"
    for i in $(seq 60); do sleep 3; $SSH $ORIN_SSH 'tail -1 ~/vla/results/serve_last.log' | grep -q READY && break; done; cur="$key"
  fi
  echo "$(date +%T) START $tag"; bash "$VLA_ROOT/server/run_clients.sh" $ORIN_HOST $ORIN_PORT $(echo $suite) $(echo $ep0) $(echo $n) "$OUT/$tag" $cargs | sed "s/^/$(date +%T) $tag /"
done 3< "$1"
stop; echo "$(date +%T) CAMPAIGN_DONE"
