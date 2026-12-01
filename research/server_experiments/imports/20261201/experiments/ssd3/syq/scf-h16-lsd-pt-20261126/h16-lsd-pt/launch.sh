#!/usr/bin/env bash
set -euo pipefail
cd /ssd3/syq/scf-h16-lsd-pt-20261126/h16-lsd-pt
source ./env.sh
exec python -u controller.py >> logs/controller.log 2>&1
