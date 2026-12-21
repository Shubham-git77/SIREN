# source on suchi before running anything here
cd ~/hep/sterile3p1/SIREN_interface/resources/examples/decaying_sterile
export LD_LIBRARY_PATH=$HOME/.local/lib:$LD_LIBRARY_PATH OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
S3=../sterile3p1
export FLUX_BNB=$S3/tables/flux_BNB.npz FLUX_NUMI=$S3/tables/flux_NuMI.npz RESP=$S3/tables/response_lar.npz MB_OSC_MISID=0
P=~/hep/venv_interface/bin/python
