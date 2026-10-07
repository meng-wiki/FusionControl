#!/bin/bash
set -euo pipefail
export DINA_PLANT_ROOT="${DINA_PLANT_ROOT:-/opt/dina_plant}"
export PYTHONPATH="${DINA_PLANT_ROOT}/python/core:${DINA_PLANT_ROOT}/python/exl-50U${PYTHONPATH:+:${PYTHONPATH}}"
exec python3 "${DINA_PLANT_ROOT}/python/exl-50U/plant_server.py" \
    --host 0.0.0.0 \
    --port "${DINA_PORT:-5558}" \
    --checkpoint-ms "${DINA_CHECKPOINT_MS:-700}"
