#!/bin/bash
# After the default scans: Table I (default), then everything again with the HKZ low-E calibration.
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
while ! grep -q SCANS_DONE out/scans.log; do sleep 10; done
NPROC=55 OUT=out $P table1.py > out/table1.log 2>&1
mkdir -p out_lowe
HKZ_LOWE=1 OUT=out_lowe bash run_scans.sh > out_lowe/scans.log 2>&1
HKZ_LOWE=1 NPROC=55 OUT=out_lowe $P table1.py > out_lowe/table1.log 2>&1
for d in out out_lowe; do OUT=$d $P plot_planes.py; done > out/plots.log 2>&1
for k in hc hf; do KERNEL=$k OUT=out $P fig2_spectra.py; KERNEL=$k HKZ_LOWE=1 OUT=out_lowe $P fig2_spectra.py; done >> out/plots.log 2>&1
echo ALL_DONE >> out/plots.log
