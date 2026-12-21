#!/bin/bash
# All HKZ figure planes on suchi.  usage: bash run_scans.sh [plane ...]
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
export OUT=${OUT:-out}; mkdir -p $OUT
export NPROC=${NPROC:-55} NX=${NX:-51} NY=${NY:-51}
PL=${@:-fig3a fig3b fig4 fig8 fig6a fig6b fig5_0 fig5_1 fig5_2 fig5_3 fig5_4 fig5_5 fig5_6 fig5_7 fig5_8}
for p in $PL; do $P scan.py $p; done
echo SCANS_DONE
