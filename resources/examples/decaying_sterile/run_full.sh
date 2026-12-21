#!/bin/bash
# Full HKZ chain on suchi (7-channel MicroBooNE): scans + Table I + plots, default then HKZ_LOWE=1; SBN spectra.
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
for d in out out_lowe; do
  mkdir -p $d; [ $d = out_lowe ] && export HKZ_LOWE=1
  OUT=$d bash run_scans.sh > $d/scans.log 2>&1
  NPROC=55 OUT=$d $P table1.py > $d/table1.log 2>&1
  OUT=$d $P plot_planes.py > $d/plots.log 2>&1
  for k in hc hf; do KERNEL=$k OUT=$d $P fig2_spectra.py; done >> $d/plots.log 2>&1
done
unset HKZ_LOWE; OUT=out $P sbn_spectra.py > out/sbn_spectra.log 2>&1
echo ALL_DONE > out/ALL_DONE
