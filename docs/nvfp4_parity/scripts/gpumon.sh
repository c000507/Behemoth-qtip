#!/bin/bash
while true; do echo "== $(date +%T)"; amd-smi monitor -p -t -u -v 2>/dev/null | tail -2; sleep ${1:-5}; done
