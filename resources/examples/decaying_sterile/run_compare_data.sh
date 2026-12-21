#!/bin/bash
# 3+1 vs decay on MiniBooNE + MicroBooNE data, strict and clip modes one after the other
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
for m in clip 0; do HKZ_LOWE=$m OUT=out_compare_$m NPROC=${NPROC:-55} $P compare_data.py > compare_data_$m.log 2>&1 || echo FAIL $m; done
echo ALL_DATA_DONE >> compare_data_0.log
