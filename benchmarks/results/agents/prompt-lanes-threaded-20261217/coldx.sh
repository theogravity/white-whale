#!/bin/bash
# Step 3 candidate arm: cold.sh with the 505k prompt and the planning fixture on the same boot.
S=$(cd "$(dirname "$0")" && pwd)
PLAN=1 N=5 PROMPTS="19000,602041 62000,602042 19000,5817 62000,5818 160000,602043" exec env -u SHELLOPTS bash "$S/cold.sh" "$@"
