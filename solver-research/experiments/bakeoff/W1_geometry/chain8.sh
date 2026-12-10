while pgrep -f "chain7.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
python run_tt.py rim240,rim240+2ring dev tt_dev > tt_dev.log 2>&1
