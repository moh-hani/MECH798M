#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
if ! command -v icoFoam >/dev/null; then
  for rc in /usr/share/openfoam/etc/bashrc /usr/lib/openfoam/openfoam1912/etc/bashrc /opt/openfoam*/etc/bashrc; do
    if [[ -f "$rc" ]]; then source "$rc"; break; fi
  done
fi
for cmd in blockMesh checkMesh icoFoam postProcess python3; do
 command -v "$cmd" >/dev/null || { echo "Missing $cmd. Follow README installation."; exit 1; }
done
root="${1:-cases}"
output="${2:-results}"
mkdir -p "$output"
{ echo "OpenFOAM version: ${WM_PROJECT_VERSION:-unknown}"; date -Iseconds; command -v icoFoam; } > "$output/run_environment.txt"
for c in "$root"/AR_*; do
 echo "Running $c"
 if [[ -d "$c/100" ]]; then echo "Existing final time in $c; use fresh cases to rerun."; exit 1; fi
 (cd "$c"; blockMesh > log.blockMesh 2>&1; checkMesh > log.checkMesh 2>&1; grep -q 'Mesh OK' log.checkMesh; icoFoam > log.icoFoam 2>&1; grep -q '^End' log.icoFoam; postProcess -func writeCellCentres -latestTime > log.centres 2>&1)
done
python3 export_dataset.py --root "$root" --output "$output"
