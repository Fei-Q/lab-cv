#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmd="${1:-help}"
if [[ $# -gt 0 ]]; then shift; fi
case "$cmd" in
  queue) exec python3 overnight.py "$@";;
  monitor) exec python3 monitor.py "$@";;
  prepare) exec python3 build.py "$@";;
  report) exec python3 compare.py "$@";;
  test) exec python3 -m unittest discover -s tests -v "$@";;
  *) echo 'Commands: queue, monitor, prepare, report, test. Read README.md.';;
esac
