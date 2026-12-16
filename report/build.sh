#!/usr/bin/env bash
# build.sh: refresh the numbers and figures of the report from the stored results, then compile the PDF.
#
#   bash report/build.sh            both steps
#   bash report/build.sh results    only the tables and figures (needs the results in $WTG_OUT/results, see wtg/paths.py)
#   bash report/build.sh pdf        only the PDF (needs latexmk and pdfLaTeX; Overleaf works as well)
#   bash report/build.sh draft      draft.pdf, the version of the repository: without names and student numbers
#
# tables/ and figures/ are generated: change scripts/make_tables.py or make_figures.py, not the files.
set -euo pipefail
cd "$(dirname "$0")"
NAME=GenAI_Final_WhenToGuide_Group8
STEPS=${*:-results pdf}

if [[ $STEPS == *results* ]]; then
    OUT=$(cd .. && python -c "from wtg import paths; print(paths.OUT.as_posix())")
    python ../scripts/make_tables.py > /dev/null
    python ../scripts/make_figures.py > /dev/null
    mkdir -p tables figures
    cp "$OUT/tables/numbers.tex" tables/
    for t in $(grep -o '\\\(test\|side\)table{[a-z0-9]*}' $NAME.tex | sed 's/.*{\(.*\)}/\1/'); do       # only what the text uses
        if [ -f "$OUT/tables/$t.tex" ]; then cp "$OUT/tables/$t.tex" tables/; else echo "no results yet: table $t"; fi
    done
    for f in $(grep -o 'figures/[a-z_0-9]*\.pdf' $NAME.tex | sort -u); do
        if [ -f "$OUT/$f" ]; then cp "$OUT/$f" figures/; else echo "no results yet: $f"; fi
    done
fi

compile() {                                                        # compile FOLDER RESULT [TeX code before the document]
    mkdir -p "$1"
    latexmk -pdf -interaction=nonstopmode -halt-on-error -outdir="$1" ${3:+-usepretex="$3"} $NAME.tex > "$1/build.log" 2>&1 \
        || { grep -A3 "^!" "$1/build.log" | head -30; exit 1; }
    cp "$1/$NAME.pdf" "$2"
    grep -h -E "undefined|Overfull|multiply" "$1/$NAME.log" | sort -u | head -20 || true
    echo "$2: $(tr -d '\n' < "$1/$NAME.log" | grep -a -o "Output written on [^(]*([0-9]* pages\?" | sed 's/.*(//') (limit 8)"
}
if [[ $STEPS == *pdf* ]]; then compile build $NAME.pdf; fi
if [[ $STEPS == *draft* ]]; then compile build/public draft.pdf '\def\publicversion{}'; fi
