#!/usr/bin/env bash
set -euo pipefail
export WM_PROJECT_DIR=/usr/share/openfoam FOAM_ETC=/usr/share/openfoam/etc
root="$1"
for c in "$root"/AR_*; do
 echo "Running $c"
 if [[ -f "$c/100/U" && -f "$c/log.icoFoam" ]] && grep -q '^End' "$c/log.icoFoam"; then echo 'Completed - skip solve'; else
 (cd "$c"; blockMesh > log.blockMesh 2>&1; checkMesh > log.checkMesh 2>&1; grep -q 'Mesh OK' log.checkMesh; icoFoam > log.icoFoam 2>&1; grep -q '^End' log.icoFoam)
 fi
 (cd "$c"; postProcess -func writeCellCentres -latestTime > log.centres 2>&1)
done
