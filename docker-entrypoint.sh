#!/bin/sh
# Make the bind-mounted volumes writable, then drop root privileges.
#
# Docker creates a missing bind-mount source directory (./data, ./runs on
# the host) as root:root. A container that starts directly as a non-root
# user then cannot write there and the first Binance download or model
# save fails with PermissionError. So the container starts as root only
# long enough to create/own the two volume directories, and then runs the
# actual command as PUID:PGID (default 1000:1000; on Unraid use 99:100,
# i.e. nobody:users, to match the usual appdata ownership).
#
# If the container is already started as a non-root user (e.g. `user:` in
# docker-compose.yml), nothing is changed and the command runs as-is.
set -e

PUID="${PUID:-1000}"
PGID="${PGID:-1000}"

if [ "$(id -u)" = "0" ]; then
    mkdir -p /app/data/cache /app/runs
    # Only the top-level volume dirs: never rewrite ownership of whatever
    # the user already keeps inside them.
    chown "$PUID:$PGID" /app/data /app/data/cache /app/runs
    export HOME=/tmp
    exec setpriv --reuid="$PUID" --regid="$PGID" --clear-groups -- "$@"
fi

exec "$@"
