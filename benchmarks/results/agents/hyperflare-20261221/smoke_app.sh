#!/bin/bash
# Session hyperflare-20261221 probe P3: app_build's T = 0 arm with the HTTP error bodies (probe_app.py); sourced by probe.sh.
UV="env -C $REPO/tools uv run -q --with tokenizers==0.22.2 python"
r=0; timeout 600 $UV "$S/probe_app.py" > "$O/smoke-app-err.out" 2>&1 || r=$?; echo "smoke_app_err rc=$r" >> "$O/$label.meta"
