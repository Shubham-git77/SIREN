#!/bin/bash
# closest-to-paper pass: HKZ_LOWE=clip (MiniBooNE daughter binning) + UB_APP_FROM=MB (MicroBooNE signal from the
# MiniBooNE-baseline nu_e excess, HKZ/Ref.[34] unfolding style)
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
export HKZ_LOWE=clip UB_APP_FROM=MB; d=out_paper; mkdir -p $d
OUT=$d bash run_scans.sh > $d/scans.log 2>&1
NPROC=55 OUT=$d $P table1.py > $d/table1.log 2>&1
OUT=$d $P appendix.py cube_I > $d/appendix.log 2>&1
OUT=$d $P plot_planes.py > $d/plots.log 2>&1
OUT=$d $P plot_appendix.py "(paper-matched)" >> $d/plots.log 2>&1
for k in hc hf; do KERNEL=$k OUT=$d $P fig2_spectra.py; done >> $d/plots.log 2>&1
echo PAPER_DONE >> $d/plots.log
