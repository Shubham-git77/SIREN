#!/bin/bash
source ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile/env.sh
DATA=out_compare_clip/compare_data.json OUT=out_compare_sbn NPROC=${NPROC:-55} $P compare_sbn.py > compare_sbn.log 2>&1 || echo FAIL >> compare_sbn.log
