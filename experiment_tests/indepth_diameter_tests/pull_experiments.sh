#!/usr/bin/env bash
# =============================================================================
# Targeted pull of lab experiments from a (mounted) share folder.
#
# Copies only what the analysis needs from each matching experiment directory:
#   dataset/                              -> base + per-cycle CSVs
#   cycles/*/machine_learning/**          -> predictions, validated points, config
#
# Usage:
#   ./pull_experiments.sh SRC_BASE MATCH_GLOB DEST_SUBDIR
#
#   SRC_BASE     absolute path to the mounted share root that CONTAINS the
#                experiment directories, e.g.
#                /run/user/1000/gvfs/smb-share:server=XXXX/base/path
#   MATCH_GLOB   shell glob matched against directory names under SRC_BASE,
#                e.g. 'RoboLab124_*074*' or 'RoboLab124_*_R*'
#   DEST_SUBDIR  name of the modality folder to pull into; experiments land in
#                data/<DEST_SUBDIR>/<experiment_name>/
#
# Examples:
#   ./pull_experiments.sh /run/user/1000/gvfs/smb-share:.../base 'RoboLab*074*'  diameter
#   ./pull_experiments.sh /run/user/1000/gvfs/smb-share:.../base 'RoboLab*_R[12]' diameter
#
# Safe to re-run: rsync only transfers changed/new files.
# =============================================================================

set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 SRC_BASE MATCH_GLOB DEST_SUBDIR" >&2
    echo "  e.g. $0 /run/user/1000/gvfs/smb-share:.../base 'RoboLab*074*' diameter" >&2
    exit 1
fi

SRC_BASE="${1%/}"
MATCH_GLOB="$2"
DEST_SUBDIR="$3"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
DST_BASE="${SCRIPT_DIR}/data/${DEST_SUBDIR}"

shopt -s nullglob
matches=( "${SRC_BASE}/"${MATCH_GLOB}/ )
shopt -u nullglob

if [[ ${#matches[@]} -eq 0 ]]; then
    echo "No directories under ${SRC_BASE} match glob: ${MATCH_GLOB}" >&2
    exit 2
fi

echo "Match glob : ${MATCH_GLOB}"
echo "Source     : ${SRC_BASE}"
echo "Destination: ${DST_BASE}"
echo "Found ${#matches[@]} matching experiment director(y/ies)."
echo

for EXP_SRC in "${matches[@]}"; do
    EXP_NAME="$(basename "${EXP_SRC}")"
    DST="${DST_BASE}/${EXP_NAME}"
    echo "Copying: ${EXP_NAME}"

    mkdir -p "${DST}/dataset" "${DST}/cycles"

    if [[ -d "${EXP_SRC}dataset" ]]; then
        rsync -a "${EXP_SRC}dataset/" "${DST}/dataset/"
    else
        echo "  WARNING: no dataset/ in ${EXP_NAME}" >&2
    fi

    if [[ -d "${EXP_SRC}cycles" ]]; then
        rsync -a \
            --include='cycle_*/' \
            --include='cycle_*/machine_learning/' \
            --include='cycle_*/machine_learning/**' \
            --exclude='*' \
            "${EXP_SRC}cycles/" "${DST}/cycles/"
    else
        echo "  WARNING: no cycles/ in ${EXP_NAME}" >&2
    fi
done

echo
echo "Done. Pulled into ${DST_BASE}"
echo "Next: fill families/target_col in config.yaml (see: python inspect_pull.py --modality ${DEST_SUBDIR})"
