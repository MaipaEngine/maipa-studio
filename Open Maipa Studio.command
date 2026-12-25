#!/bin/zsh
cd "${0:A:h}"
if curl -fsS http://127.0.0.1:8080/api/status 2>/dev/null | grep -q '"state"'; then
  open http://127.0.0.1:8080
else
  exec .venv/bin/python studio.py --open
fi
