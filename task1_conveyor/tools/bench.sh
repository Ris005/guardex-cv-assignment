#!/bin/sh
# Score the counter on several synthetic scenes (different random seeds).
cd "$(dirname "$0")/.."
for seed in ${@:-7 11 23 31 42}; do
  python3 tools/make_test_video.py --seed $seed --out samples/seed$seed.mp4 >/dev/null
  python3 conveyor_counter.py --source samples/seed$seed.mp4 --config samples/seed${seed}_config.json \
      --log output/seed$seed.csv --summary output/seed$seed.json >/dev/null
  python3 tools/evaluate.py samples/seed${seed}_truth.json output/seed$seed.json output/seed$seed.csv | python3 -c "
import sys,json;t=sys.stdin.read();d=json.loads(t[:t.index('pred')])
print('seed $seed  true',d['true_count'],' counted',d['counted'],' matched',d['matched'],' belt MAE',d['belt_speed_MAE_cm_s'],'cm/s')"
done
