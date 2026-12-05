#!/bin/sh
# Container entrypoint: a virtual display, then the command itself.
#
# The command REPLACES this shell (exec), so the server is the direct child
# of the init process and receives `docker stop` itself: it closes its
# browsers, which then write their cookies to the profiles in the volume.
# (Under xvfb-run the wrapper script took the signal and the container died
# before the server had closed anything.)
set -eu
if [ -z "${DISPLAY:-}" ]; then
  n=99
  rm -f "/tmp/.X${n}-lock" "/tmp/.X11-unix/X${n}"   # left by a killed container
  Xvfb ":${n}" -screen 0 "${SEARCHIO_XVFB_SCREEN:-1920x1080x24}" -nolisten tcp >/dev/null 2>&1 &
  i=0
  while [ ! -S "/tmp/.X11-unix/X${n}" ] && [ "$i" -lt 100 ]; do
    sleep 0.1
    i=$((i + 1))
  done
  export DISPLAY=":${n}"
fi
exec "$@"
