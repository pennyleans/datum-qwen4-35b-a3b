#!/bin/bash
set -eu
cd /work
umask 077
fetch(){
 name=$1
 sz=$(awk -v k="$name" '$1==k {print $2}' SIZES)
 for n in 1 2 3;do
   if test "$(stat -c%s "$name" 2>/dev/null || echo 0)" -eq "$sz";then break;fi
   curl --proto '=https' --max-redirs 5 -fsSL --connect-timeout 18 --max-time 3100 -C - -o "$name" -K "${name%.dpf}.cfg" 2> "$name.err" && break
   sleep 3
 done
 test "$(stat -c%s "$name")" = "$sz"
 grep -F "  $name" WEIGHTS|sha256sum -c -
 rm -f "${name%.dpf}.cfg"
 touch "$name.ok"
 date -u
}
for k in "$@";do fetch "$k" & done
wait
