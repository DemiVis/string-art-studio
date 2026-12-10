while pgrep -f "chain11.sh" >/dev/null; do sleep 5; done
export NUMBA_NUM_THREADS=1
python run_tt.py rim360,rim240+in60,rim240+in240,rim240+grid40 dev tt_dev > tt_dev2.log 2>&1
