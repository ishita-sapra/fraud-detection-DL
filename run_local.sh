#!/bin/zsh
# Full local run (data prep + all experiments). Keeps the Mac awake while running.
set -e
cd "$(dirname "$0")"
export QRF_DATA="${QRF_DATA:-$HOME/qrfraud_data}" QRF_PROFILE="${QRF_PROFILE:-fast}" PYTHONPATH=src
caffeinate -ims .venv/bin/python -m qrfraud.data
caffeinate -ims .venv/bin/python -m qrfraud.experiments
