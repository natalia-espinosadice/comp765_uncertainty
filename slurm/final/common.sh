# sourced by every job of the final study
module load python/3.10
source ${UWM_VENV:-$HOME/venvs/uwm-cu126}/bin/activate
export MINARI_DATASETS_PATH=$SCRATCH/minari
export FINAL=${FINAL:-$SCRATCH/final}
export WMROOT=${WMROOT:-$SCRATCH/uwm_runs}
mkdir -p $FINAL/policies $SCRATCH/final_data
