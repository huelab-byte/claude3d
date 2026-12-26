#!/bin/sh
# The same as studio.cmd, for Git Bash (there a .cmd file stumbles over spaces in its arguments).
here=$(cd "$(dirname "$0")" && pwd)
export PYTHONUTF8=1
exec "$here/.venv/Scripts/python.exe" "$here/studio/cli.py" "$@"
