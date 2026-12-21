#!/bin/bash
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
$P refine_fits.py sbn > refine_sbn.log 2>&1 || echo FAIL >> refine_sbn.log
for m in clip 0; do HKZ_LOWE=$m OUT=out_compare_$m $P refine_fits.py data > refine_data_$m.log 2>&1 || echo FAIL >> refine_data_$m.log; done
echo REFINE_ALL_DONE >> refine_data_0.log
