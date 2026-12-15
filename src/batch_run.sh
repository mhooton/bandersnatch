#!/bin/bash
# Kept so that ./batch_run.sh goes on working. It is now "quoits batch".
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)/quoits/batch_run.sh" "$@"
