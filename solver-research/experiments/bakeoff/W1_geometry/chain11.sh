while pgrep -f "chain10.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
W1_SETUP=two-tone python run_clg.py rim240,rim240+2ring dev clgtt_dev > clgtt_dev.log 2>&1
