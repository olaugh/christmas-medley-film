#!/bin/sh
# runs a check without EEVEE's chatter
cd "$(dirname "$0")" && ../../build/xmas-anim/venv-3.13/bin/python reindeer_test.py "$@" 2>&1 | grep -v -i -E 'warn|: [0-9.]+ s$' | tail -25
