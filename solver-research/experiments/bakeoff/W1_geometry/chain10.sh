while pgrep -f "chain9.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
python run_tt.py rim240,rim240+2ring full tt_full > tt_full.log 2>&1
python run_clg.py rim240,rim240+2ring full clg_full > clg_full.log 2>&1
