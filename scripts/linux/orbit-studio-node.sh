#!/bin/sh
set -eu
ROOT=$(CDPATH= cd -- "$(dirname -- "$0")/../.." && pwd -P)
cd "$ROOT"
if [ -z "${INVOCATION_ID:-}" ]; then
    echo 'Orbit Studio: systemd 사용자 단위 밖에서 시작합니다.' >&2
fi
exec "$ROOT/.venv/bin/python" -B -m stage2_web.server --port "${ORBIT_STUDIO_PORT:-8012}"
