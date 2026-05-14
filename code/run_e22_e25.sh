#!/bin/bash
# Wait for E21 to finish, then run E22, E23, E24, E25 sequentially.
: "${HF_TOKEN:?HF_TOKEN must be set in the environment before running this script}"
export HF_TOKEN
cd /Users/pedro/Desktop/eml_v2/code

PY=/Users/pedro/Desktop/autoresearch_p2/.venv/bin/python
LOGS=/Users/pedro/Desktop/eml_v2/logs
RES=/Users/pedro/Desktop/eml_v2/results

echo "[$(date)] waiting for E21…"
until [ -f $RES/e21_scaled_matrix.tsv ] || ! pgrep -f e21_scaled_matrix.py > /dev/null; do
    sleep 30
done
echo "[$(date)] E21 done. Starting E22…"

$PY -u e22_vocab_projection.py 2>&1 | tee $LOGS/e22.log
echo "[$(date)] E22 done. Starting E23…"

$PY -u e23_token_position.py 2>&1 | tee $LOGS/e23.log
echo "[$(date)] E23 done. Starting E24…"

$PY -u e24_bootstrap.py 2>&1 | tee $LOGS/e24.log
echo "[$(date)] E24 done. Starting E25…"

$PY -u e25_intervention.py 2>&1 | tee $LOGS/e25.log
echo "[$(date)] All E21-E25 complete."
