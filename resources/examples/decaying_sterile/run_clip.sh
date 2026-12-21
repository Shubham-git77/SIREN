#!/bin/bash
# HKZ_LOWE=clip pass (mechanistic low-energy migration): scans, Table I, plots, appendix cube_I
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
export HKZ_LOWE=clip; d=out_clip; mkdir -p $d
while ! grep -q APPENDIX_DONE out/appendix.log 2>/dev/null; do sleep 10; done
OUT=$d bash run_scans.sh > $d/scans.log 2>&1
NPROC=55 OUT=$d $P table1.py > $d/table1.log 2>&1
OUT=$d $P appendix.py cube_I > $d/appendix.log 2>&1
OUT=$d $P plot_planes.py > $d/plots.log 2>&1
OUT=$d $P plot_appendix.py "(clip)" >> $d/plots.log 2>&1
for k in hc hf; do KERNEL=$k OUT=$d $P fig2_spectra.py; done >> $d/plots.log 2>&1
for x in out out_lowe; do OUT=$x $P plot_appendix.py; done >> $d/plots.log 2>&1
echo CLIP_DONE >> $d/plots.log
