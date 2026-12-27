#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
cmd="${1:-help}"; if [[ $# -gt 0 ]]; then shift; fi
case "$cmd" in
 prepare) exec python3 build.py "$@";;
 queue) exec python3 run_queue.py "$@";;
 monitor) exec python3 monitor.py "$@";;
 report|export) exec python3 compare.py "$@";;
 test) exec python3 -m unittest discover -s tests -v "$@";;
 *) echo 'Commands: prepare, queue, monitor, report, export, test. Read README.md.';;
esac
