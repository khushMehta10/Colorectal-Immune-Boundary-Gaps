#!/bin/bash
# Download the open-access slides listed in a GDC manifest from the GDC API, with resume and md5 check.
# Usage (from the repository root):
#   bash 1_download/download_slides.sh [MANIFEST] [OUT_DIR] [PARALLEL]
# Defaults: cohort/gdc_manifest_tcga_coad_diagnostic_slides.tsv, ${DATA_ROOT:-data}/slides, 4 parallel downloads.
# A file whose md5 already matches is skipped; each file is tried up to 5 times (RETRY is printed after each failed
# try). Prints OK, SKIP, RETRY or FAIL per file and DONE at the end.
manifest=${1:-cohort/gdc_manifest_tcga_coad_diagnostic_slides.tsv}
outdir=${2:-${DATA_ROOT:-data}/slides}
par=${3:-4}
mkdir -p "$outdir"

fetch() {
    id=$1; name=$2; md5=$3; outdir=$4
    f="$outdir/$name"
    if [ -f "$f" ] && [ "$(md5sum "$f" | cut -d' ' -f1)" = "$md5" ]; then
        echo "SKIP $name"; return
    fi
    for try in 1 2 3 4 5; do
        curl -sS -L --fail -C - --retry 3 -o "$f.part" "https://api.gdc.cancer.gov/data/$id"
        if [ "$(md5sum "$f.part" | cut -d' ' -f1)" = "$md5" ]; then
            mv "$f.part" "$f"; echo "OK $name"; return
        fi
        echo "RETRY $try $name"; rm -f "$f.part"; sleep 10
    done
    echo "FAIL $name"
}
export -f fetch

tail -n +2 "$manifest" | awk -F'\t' -v o="$outdir" '{print $1, $2, $3, o}' \
    | xargs -P "$par" -n 4 bash -c 'fetch "$@"' _
echo "DONE"
