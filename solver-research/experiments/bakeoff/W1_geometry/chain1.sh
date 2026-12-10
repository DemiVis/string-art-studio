while pgrep -f "run.py rim240,rim180" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
W1_HEAD=0 W1_TAG=_h0 python run.py rim180+in60,rim240+in60,rim240+2ring,rim240+grid,rim240+grid40,rim240+in240 dev dev_h0 > dev_h0.log 2>&1
python run.py rim240+grid40,rim240+in240,rim360 dev dev > dev2.log 2>&1
