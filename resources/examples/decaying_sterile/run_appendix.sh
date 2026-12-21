#!/bin/bash
# HKZ appendix cubes (Fig. 9-12) on suchi
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
OUT=out $P appendix.py cube_I cube_osc fig11 > out/appendix.log 2>&1
HKZ_LOWE=1 OUT=out_lowe $P appendix.py cube_I > out_lowe/appendix.log 2>&1
echo APPENDIX_DONE >> out/appendix.log
