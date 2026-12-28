#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

# Saved only after a complete install, so a failed one is retried and changed
# requirements reach an existing environment.
installed=.venv/installed-requirements.txt

if ! cmp -s requirements.txt "$installed"; then
    [ -x .venv/bin/pip ] || python3 -m venv .venv
    .venv/bin/pip install -r requirements.txt
    cp requirements.txt "$installed"
fi

exec .venv/bin/python shooter.py
