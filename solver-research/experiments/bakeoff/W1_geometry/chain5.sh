while pgrep -f "chain2.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
W1_CLEAR=0.6 W1_HEAD=0.4 W1_TAG=_fine python run.py rim240+in60,rim240+2ring dev dev_fine > dev_fine.log 2>&1
python run.py rim240+2ring,rim240+in60 full full > full1.log 2>&1
