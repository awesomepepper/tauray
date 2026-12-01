#!/usr/bin/env bash
set -euo pipefail
cd /ssd9/syq/scf-h16-pt-20261128/h16-pt
source ./env.sh
exec python -u controller.py >> logs/controller.log 2>&1
