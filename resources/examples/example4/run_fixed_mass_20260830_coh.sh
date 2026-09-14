#!/bin/bash
# FIXED-MASS coupling fit, COHERENT-upscatter control (2026-08-30).
#
# Companion to run_fixed_mass_20260830.sh, which runs the nucleon limit. This one
# keeps the upscatter COHERENT off the carbon nucleus while applying the other two
# corrections (measured e-like efficiency, <10 deg pair cut), so the three factors
# between the Aug-27 result and today's can be separated: Aug-27 = none of them,
# this run = two of them, the nucleon run = all three.
#
# The 2026-08-27 result (P_hat = 1.32e-7 against the paper's 1.3e-7, agreement to
# 1.5%) was obtained BEFORE three corrections to analytic_vec_mb, each of which
# changes the predicted rate and therefore the fitted coupling:
#   1. eff_elike: flat 0.20 placeholder -> the measured MiniBooNE e-like curve
#   2. the <10 deg e+e- pair-separation cut, previously assumed 100% efficient
#   3. the chi N -> chi' N upscatter in the NUCLEON limit (Dutta-Kim Table I)
# Together they took A_evis from 1.00 to 4.39, so the coupling must move by
# sqrt(4.39) = 2.1x. This re-run measures it properly.
#
# Writes to FRESH directories so the Aug-27 baseline in runs/fixedmass{,_single}
# stays intact for comparison. Identical environment otherwise (same flux file,
# same NDEC, same masses) so the only thing that changed is the engine.
PY=/home/bbehera/miniforge3/envs/siren_ubaid/bin/python
E=/home/bbehera/SIREN/resources/examples/example4
R=$E/runs
cd $E || exit 1
export SIREN_DNT_DIR=/home/bbehera/SIREN/resources/processes/DarkNewsTables
export DK2NU_FILE=/home/bbehera/data/nubeamHighSample.dk2nu.root
export UPS_REGIME=${UPS_REGIME:-coherent}
export NDEC=${NDEC:-100}
mkdir -p "$E/runlogs"

# --- double-mediator: the paper's Table I benchmark is m_V2 = 200 MeV ----------
d="$R/fixedmass_20260830_coh"; mkdir -p "$d"
export MASSES="31.4,60,100,150,200,300,500"
for em in stat quad; do
  echo "===== double  ERR_MODE=$em  start $(date +%H:%M:%S)"
  MCMC_OUT="$d" ERR_MODE="$em" nice -n 10 $PY -u fit_fixed_mass.py \
      > "$E/runlogs/fixedmass_20260830_coh_$em.log" 2>&1
  echo "===== double  ERR_MODE=$em  exit=$?  $(date +%H:%M:%S)"
done

# --- single-mediator emulation: m_V2 = m_V1 = 17 MeV, m_chi' = 40 MeV ---------
# The paper states m_V2 is irrelevant there (eps2 = eps1, g'2 -> g'1), so the
# double-mediator code path is run with the two mediator masses degenerate.
# Paper Table I single-mediator product is 3.6e-9; the script's P0 anchor stays
# at the double-mediator 1.3e-7, so read P_hat and compare by hand.
s="$R/fixedmass_single_20260830_coh"; mkdir -p "$s"
export MASSES="17"
export VEC_M_CHI=0.008 VEC_M_CHI_PRIME=0.040 VEC_M_V1=0.017
for em in stat quad; do
  echo "===== single  ERR_MODE=$em  start $(date +%H:%M:%S)"
  MCMC_OUT="$s" ERR_MODE="$em" nice -n 10 $PY -u fit_fixed_mass.py \
      > "$E/runlogs/fixedmass_single_20260830_coh_$em.log" 2>&1
  echo "===== single  ERR_MODE=$em  exit=$?  $(date +%H:%M:%S)"
done
echo "FIXED-MASS RE-RUN FINISHED $(date +%H:%M:%S)"
