#!/usr/bin/env bash
# Live end-to-end test of triage on held-out puzzles (ConceptARC, never used to fit the predictor).
# Run inside tmux:  bash scripts/run_live_partner.sh 2>&1 | tee -a runs/live.log
# Two runs with the same config; the only difference is --triage. ~3 h total. Resumes if rerun.
set -uo pipefail
cd "$(dirname "$0")/.."
source /opt/pytorch/bin/activate 2>/dev/null || true
test -f runs/baseline-rearc-0.5b/adapter/adapter_config.json || { echo "missing runs/baseline-rearc-0.5b/adapter"; exit 1; }
[ -d data/conceptarc ] || bash scripts/download_conceptarc.sh

python -m arc_ttt.ttt.run --config configs/ttt_live.yaml --split conceptarc --out-dir runs/conceptarc/live-fixed
python -m arc_ttt.ttt.run --config configs/ttt_live.yaml --split conceptarc --out-dir runs/conceptarc/live-triage \
  --triage configs/triage_predictor.json
python -m arc_ttt.ttt.triage live runs/conceptarc/live-fixed runs/conceptarc/live-triage --out runs/conceptarc/live-summary.txt

mkdir -p results/final/live-fixed results/final/live-triage
cp runs/conceptarc/live-fixed/ttt.shard0.jsonl runs/conceptarc/live-fixed/load_seconds.shard0.txt results/final/live-fixed/
cp runs/conceptarc/live-triage/ttt.shard0.jsonl runs/conceptarc/live-triage/load_seconds.shard0.txt results/final/live-triage/
cp runs/conceptarc/live-summary.txt results/final/
echo "LIVE RUNS DONE: results copied into results/final/, ready to git add/commit/push"
[ "${NO_SHUTDOWN:-0}" = "1" ] || sudo shutdown -h now
