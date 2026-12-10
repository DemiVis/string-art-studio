while pgrep -f "chain3.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
W1_CLEAR=0.6 W1_HEAD=0.4 W1_TAG=_fine python run.py rim240+in60,rim240+2ring,rim240+grid40 dev dev_fine > dev_fine.log 2>&1
