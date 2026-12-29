#!/usr/bin/env bash
# sudo clocks.sh save|max|restore|show    max = jetson_clocks (locks CPU/GPU/EMC at the MAXN maximum); save/restore use their own state file
U=${VLA_USER:-$SUDO_USER}; F=$(eval echo ~$U)/vla/jetson_clocks.saved
case $1 in
 save) [ -f $F ] || jetson_clocks --store $F; ls -la $F;;
 max) jetson_clocks;;
 restore) jetson_clocks --restore $F;;
esac
jetson_clocks --show | grep -E 'GPU|EMC|cpu0:|cpu11:|NV Power|FAN'
