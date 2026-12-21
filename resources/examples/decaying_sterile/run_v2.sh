#!/bin/bash
# 2026-12-21 fixes: redo all SBN terms (scans, Table I points), plots and SBN spectra into out*_v2
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
D="out out_clip out_paper"
NX=51 NY=51 NPROC=${NPROC:-55} $P rerun_sbn.py $D || exit 1
for d in $D; do OUT=${d}_v2 $P plot_planes.py > ${d}_v2/plots.log 2>&1 & done
OUT=out_v2 $P sbn_spectra.py > out_v2/sbn_spectra.log 2>&1 &
wait; echo V2_DONE
