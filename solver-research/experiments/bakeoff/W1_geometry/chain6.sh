while pgrep -f "chain5.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
python run_clg.py rim240,rim240+2ring dev clg_dev > clg_dev.log 2>&1
