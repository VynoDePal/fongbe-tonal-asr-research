#!/bin/bash
# Verifie que le processus infer.py n ouvre aucun socket reseau (inet/inet6) pendant la mesure.
for i in $(seq 1 30); do
  for p in $(pgrep -f "[s]cripts/infer.py"); do
    n=$(ls -l /proc/$p/fd 2>/dev/null | grep -c socket:)
    inodes=$(ls -l /proc/$p/fd 2>/dev/null | grep -o "socket:[[0-9]*]" | grep -o "[0-9]*")
    inet=0; for ino in $inodes; do grep -q " $ino " /proc/net/tcp /proc/net/tcp6 /proc/net/udp /proc/net/udp6 2>/dev/null && inet=$((inet+1)); done
    echo "$(date +%T) pid=$p sockets=$n inet=$inet"
  done
  sleep 20
done
