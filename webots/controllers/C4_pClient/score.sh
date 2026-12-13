#!/usr/bin/env bash
# Scores of the last run. Usage: ./score.sh [C3_supervisor directory]
# Default: this folder is webots/controllers/C4_pClient of ciberRatoTools.
HERE="$(cd "$(dirname "$0")" && pwd)"
SUP="${1:-$HERE/../C3_supervisor}"
MAP="$HERE/mapping.map"; PLAN="$HERE/planning.path"
for f in "$SUP/planning.out" "$MAP" "$PLAN"; do
  [ -f "$f" ] || { echo "Missing $f: run the simulation first"; exit 1; }
done
if command -v gawk >/dev/null; then
  cd "$SUP" || exit 1
  echo "--- mapping score of the agent";  gawk -f mapping_score.awk planning.out "$MAP"
  echo "--- best possible mapping score"; gawk -f mapping_score.awk planning.out planning.out
  echo "--- planning score (best is 1.0)"; gawk -f planning_score.awk planning.out "$PLAN" | tail -n 5
else
  python3 "$HERE/tools/score.py" "$SUP/planning.out" "$MAP" "$PLAN"
fi
