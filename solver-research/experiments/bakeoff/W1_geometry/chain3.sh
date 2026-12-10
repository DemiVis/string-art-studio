while pgrep -f "chain2.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
python run.py rim240+2ring,rim240+in60 full full > full1.log 2>&1
