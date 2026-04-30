#!/bin/sh
set -eu

mkdir -p /home/appuser/.tradingagents
chown -R appuser:appuser /home/appuser/.tradingagents
chown -R appuser:appuser /home/appuser/app

if [ "$#" -eq 0 ]; then
  set -- tradingagents
elif [ "$1" != "tradingagents" ]; then
  set -- tradingagents "$@"
fi

exec runuser -u appuser -- "$@"
