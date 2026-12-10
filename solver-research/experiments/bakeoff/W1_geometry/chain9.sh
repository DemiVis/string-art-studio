while pgrep -f "chain8.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
python choose.py rim240+2ring > choose.log 2>&1
