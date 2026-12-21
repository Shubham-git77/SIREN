#!/bin/bash
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
until grep -q REFINE_ALL_DONE refine_data_0.log 2>/dev/null; do sleep 5; done
$P refine_fits.py sbn > refine_sbn.log 2>&1 || echo FAIL >> refine_sbn.log
echo SBN_END >> refine_sbn.log
