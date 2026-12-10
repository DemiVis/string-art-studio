while pgrep -f "chain6.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
python run.py rim240+in120 dev dev > dev4.log 2>&1
