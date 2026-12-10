while pgrep -f "chain12.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
W1_SETUP=two-tone python run_clg.py rim240+2ring full clgtt_full > clgtt_full.log 2>&1
