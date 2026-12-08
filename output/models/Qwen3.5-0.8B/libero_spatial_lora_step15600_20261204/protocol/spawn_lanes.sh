set -eu
r=$1;td=$2;first=$3;last=$4
for ((i=first;i<=last;i++)); do
 case $((i%5)) in 0|1) gp=4;; 2|3) gp=3;; 4) gp=2;; esac
 tag=engine4; if ((i%2)); then tag=engine6; fi
 unit=$(printf 'easg-15600-lib-%02d' "$i")
 systemd-run --user --collect --unit="$unit" --working-directory="$PWD" /bin/bash "$r/protocol/worker.sh" "$r" "$td" "$tag" "$gp" "$i"
 sleep 0.45
done
