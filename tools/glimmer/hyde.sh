#!/bin/bash
# Local guarded launch. Leave the global model and agent choices alone.
set -eu
src=$(cd "$(dirname "$0")" && pwd)
g=/mnt/f/cint-build/astra-glimmer
base="$HOME/.local/share/glimmer-daily"
mkdir -p "$base"
case "${1:-}" in
serve)
    shift
    dir=$(mktemp -d "$base/run.XXXXXXXX")
    echo "Local receipts in $dir"
    echo $$ > "$dir/server.pid"
    exec "$HOME/.local/share/datum-glimmer-p1/bin/python" -Bu "$src/serve.py" \
        --model "$g/weights" --assistant "$g/dflash" --guard "$g/guard.py" --log "$dir/requests.jsonl" "$@"
    ;;
stop)
    # Match the executable arguments and log path, even after PID recycling.
    for pidfile in "$base"/run.*/server.pid; do
        [ -r "$pidfile" ] || continue
        pid=$(<"$pidfile")
        [[ $pid =~ ^[0-9]+$ ]] || continue
        [ -r /proc/"$pid"/cmdline ] || continue
        grep -Fxzq "$src/serve.py" /proc/"$pid"/cmdline || continue
        grep -Fxzq "${pidfile%/*}/requests.jsonl" /proc/"$pid"/cmdline || continue
        kill -TERM "$pid"
        echo "Stopping Glimmer $pid"
    done
    ;;
chat|handoff)
    profile=$1
    shift
    curl -fsS --max-time 4 http://127.0.0.1:11436/v1/models >/dev/null || {
        echo 'Start Glimmer and wait for Ready first.' >&2
        exit 1
    }
    if [ "$profile" = handoff ]; then
        export OPENCODE_CONFIG="$src/opencode.handoff.json"
        exec "$HOME/.opencode/bin/opencode" --standalone "$@"
    fi
    export OPENCODE_CONFIG="$base/glimmer.json"
    cp "$src/opencode.json.example" "$OPENCODE_CONFIG"
    exec "$HOME/.opencode/bin/opencode" --standalone "$@"
    ;;
*) echo "Use $0 serve, chat, handoff or stop" >&2;exit 1;;
esac
