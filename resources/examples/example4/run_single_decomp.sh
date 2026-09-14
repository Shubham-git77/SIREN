#!/bin/bash
# Decompose the single-mediator discrepancy into its two candidate causes.
#
# The single-mediator row is emulated inside the double-mediator code path by
# setting m_V2 = m_V1 = 17 MeV, and it ALSO carries a different m_chi' (40 MeV
# instead of 50). Those are two changes at once, so the 7.2x cannot be attributed
# until they are separated. This runs the full 2x2:
#
#            m_V2 = 200 MeV        m_V2 = 17 MeV
#   m_chi'=50   double benchmark      propagator only
#   m_chi'=40   phase space only      single emulation
#
# Ratios across a row isolate the PROPAGATOR (m_V2), down a column the chi'->chi V1
# PHASE SPACE (m_chi', threshold at m_chi + m_V1 = 25 MeV, so 40 MeV leaves 15 MeV
# of margin against 25).
PY=/home/bbehera/miniforge3/envs/siren_ubaid/bin/python
E=/home/bbehera/SIREN/resources/examples/example4
cd $E || exit 1
export SIREN_DNT_DIR=/home/bbehera/SIREN/resources/processes/DarkNewsTables
export DK2NU_FILE=/home/bbehera/data/nubeamHighSample.dk2nu.root
export UPS_REGIME=${UPS_REGIME:-incoherent}
export NDEC=${NDEC:-100}
export MASSES="17,200"
export VEC_M_CHI=0.008 VEC_M_V1=0.017
mkdir -p "$E/runlogs"
for mcp in 0.040 0.050; do
  d="$E/runs/decomp_mcp${mcp}"; mkdir -p "$d"
  echo "===== m_chi' = $mcp GeV  start $(date +%H:%M:%S)"
  VEC_M_CHI_PRIME=$mcp MCMC_OUT="$d" ERR_MODE=stat nice -n 10 $PY -u fit_fixed_mass.py \
      > "$E/runlogs/decomp_mcp${mcp}.log" 2>&1
  echo "===== m_chi' = $mcp GeV  exit=$?  $(date +%H:%M:%S)"
done
echo "DECOMP FINISHED $(date +%H:%M:%S)"
