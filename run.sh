#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Saved only after a complete install, so a failed one is retried and changed
# requirements reach an existing environment.
installed=.venv/installed-requirements.txt

is_supported() {
    "$1" -c 'import sys; sys.exit(sys.version_info < (3, 14))' 2>/dev/null
}

# An environment keeps the Python that created it, even after an upgrade. Replace
# one that is too old or broken, or every launch would fail the same way.
if ! is_supported .venv/bin/python; then
    if ! is_supported python3; then
        found=$(python3 --version 2>/dev/null || echo none)
        echo "Python 3.14 or newer is required. Found: $found" >&2
        exit 1
    fi
    python3 -m venv --clear .venv
fi

if ! cmp -s requirements.txt "$installed"; then
    [ -x .venv/bin/pip ] || python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    cp requirements.txt "$installed"
fi

exec .venv/bin/python shooter.py
