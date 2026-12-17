#!/bin/bash
# Step 3 control arm with the 505k prompt.
S=$(cd "$(dirname "$0")" && pwd)
N=5 PROMPTS="19000,602041 62000,602042 19000,5817 62000,5818 160000,602043" exec env -u SHELLOPTS bash "$S/cold.sh" "$@"
