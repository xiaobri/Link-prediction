#!/usr/bin/env bash
# Download only the public source files used in this experiment.
set -euo pipefail
cd "$(dirname "$0")"
CHECKSUMS="$PWD/round4/sources.sha256"
mkdir -p "${LP_ROOT:-.}"
cd "${LP_ROOT:-.}"
mkdir -p data/jodie

fetch_source() {
    local FILE="$1" URL="$2" HASH
    HASH=$(awk -v file="$FILE" '$2==file {print $1}' "$CHECKSUMS")
    [[ -n "$HASH" ]]
    if [[ ! -f "$FILE" ]]; then
        curl -fLsS --retry 3 --connect-timeout 20 "$URL" -o "$FILE.part"
        printf '%s  %s\n' "$HASH" "$FILE.part" | sha256sum --check -
        mv "$FILE.part" "$FILE"
    fi
    printf '%s  %s\n' "$HASH" "$FILE" | sha256sum --check -
}

fetch_dtgb() {
    local NAME="$1" ID="$2"
    fetch_source "data/$NAME.zip" "https://drive.usercontent.google.com/download?id=$ID&export=download&confirm=t"
    mkdir -p "data/$NAME"
    unzip -n -j "data/$NAME.zip" '*.csv' -x '*__MACOSX*' -d "data/$NAME"
    [[ -s "data/$NAME/edge_list.csv" && -s "data/$NAME/relation_text.csv" ]]
}

fetch_dtgb Enron 1kjToznpgcHtIHbVptgSUOsKRlToeAMbq
fetch_dtgb Amazon_movies 10fltK_trqM1c-6f6S_xp4qu4iU5XolKt
fetch_dtgb Yelp 1hvESkRfi8DYDDDustEJuNvdYEbC6UHdm
fetch_dtgb GDELT 1nme-I-3Jdyb3Hj7znIXBUhqUyVPeD-q7
fetch_dtgb ICEWS1819 1__BCmbo5pbVL_r03pjWEbWso5YrpuEsl
fetch_dtgb Googlemap_CT 1hz5Y-o-c6Qg4Dowu-5o348Imq5zkxet2
fetch_dtgb Stack_elec 1i6yHkIyNyR1EVaOC-2AkuqtGltuKjt3x
fetch_dtgb Stack_ubuntu 1MPxsrn_2A-dRsAx1zalboWOBtMwT_Cde
fetch_source data/jodie/lastfm.csv https://snap.stanford.edu/jodie/lastfm.csv
fetch_source data/jodie/wikipedia.csv https://snap.stanford.edu/jodie/wikipedia.csv
fetch_source data/jodie/tgl_reddit.csv https://s3.us-west-2.amazonaws.com/dgl-data/dataset/tgl/REDDIT/edges.csv
