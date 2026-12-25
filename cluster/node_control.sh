#!/usr/bin/env bash
set -uo pipefail
SYS=${SYS:-/sys}; PORT=${PORT:-5600}; BAK=${BAK:-/tmp/node_control_bak}; SUDO=${SUDO-sudo -n}
mkdir -p "$BAK"
gpu_dir () { ls -d $SYS/class/devfreq/*gpu* $SYS/class/devfreq/*gv11b* $SYS/class/devfreq/*ga10b* 2>/dev/null | head -1; }
put () { echo "$1" | $SUDO tee "$2" > /dev/null; }
fix () {
  [[ -f "$BAK/$5" ]] || echo "$(cat "$1/$2") $(cat "$1/$3")" > "$BAK/$5"
  if [[ "$4" -lt "$(cat "$1/$2")" ]]; then put "$4" "$1/$2"; put "$4" "$1/$3"; else put "$4" "$1/$3"; put "$4" "$1/$2"; fi
}
back () {
  [[ -f "$BAK/$4" ]] || return 0
  read -r mn mx < "$BAK/$4"; put "$mx" "$1/$3"; put "$mn" "$1/$2"; rm -f "$BAK/$4"
}
case "${1:-}" in
  state)
    hostname; nvpmodel -q 2>/dev/null | tr '\n' ' '; echo
    for c in $SYS/devices/system/cpu/cpu[0-9]*/cpufreq; do echo -n "$(basename "$(dirname "$c")")=$(cat "$c/scaling_min_freq")-$(cat "$c/scaling_max_freq") "; done; echo
    g=$(gpu_dir); [[ -n "$g" ]] && echo "gpu=$(cat "$g/min_freq")-$(cat "$g/max_freq")"
    chronyc tracking 2>/dev/null | grep -E "System time|RMS offset|Root delay" ;;
  cpu-list) cat $SYS/devices/system/cpu/cpu0/cpufreq/scaling_available_frequencies ;;
  gpu-list) cat "$(gpu_dir)/available_frequencies" ;;
  cpu) for c in $SYS/devices/system/cpu/cpufreq/policy*; do fix "$c" scaling_min_freq scaling_max_freq "$2" "cpu_$(basename "$c")"; done ;;
  cpu-restore) for c in $SYS/devices/system/cpu/cpufreq/policy*; do back "$c" scaling_min_freq scaling_max_freq "cpu_$(basename "$c")"; done ;;
  gpu) fix "$(gpu_dir)" min_freq max_freq "$2" gpu ;;
  gpu-restore) back "$(gpu_dir)" min_freq max_freq gpu ;;
  pause) pkill -STOP -f '[c]luster.py agent'; sleep "$2"; pkill -CONT -f '[c]luster.py agent' ;;
  drop)
    rules () { for d in "INPUT ! -i lo" "OUTPUT ! -o lo"; do for q in --dport --sport; do $SUDO iptables "$1" $d -p tcp $q "$PORT" -j DROP; done; done; }
    rules -I; trap 'rules -D' EXIT; sleep "$2" ;;
  *) echo "usage: node_control.sh state|cpu-list|gpu-list|cpu KHZ|cpu-restore|gpu HZ|gpu-restore|pause S|drop S"; exit 1 ;;
esac
