while pgrep -f "chain1.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
W1_CLEAR=0 W1_TAG=_nc python run.py rim240+in60,rim240+2ring,rim240+grid40,rim240+in240 dev dev_nc > dev_nc.log 2>&1
python run.py rim240+dark60,rim240+dark120 dev dev > dev3.log 2>&1
