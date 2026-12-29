#!/usr/bin/env bash
# usage: run_clients.sh HOST PORT SUITE EP0 EPISODES OUTDIR [extra client args...]   one process per task (10 parallel; TASKS="0 1" limits them)
H=$1 P=$2 S=$3 E0=$4 N=$5 O=$6; shift 6
. "$(dirname "${BASH_SOURCE[0]}")/libero_env.sh"; cd "$VLA_ROOT"; mkdir -p $O
for T in ${TASKS:-0 1 2 3 4 5 6 7 8 9}; do
  $LPY server/libero_client.py --host $H --port $P --suite $S --task $T --ep0 $E0 --episodes $N --out $O/t$T.jsonl "$@" > $O/t$T.log 2>&1 &
done; wait
cat $O/t*.jsonl | python3 -c "
import sys,json;r=[json.loads(l) for l in sys.stdin if l.strip()]
print('TOTAL',sum(x['success'] for x in r),'/',len(r))"
