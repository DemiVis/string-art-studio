while pgrep -f dev_tt.sh >/dev/null; do sleep 10; done
I=astronaut,cat,horse,coins,cameraman,bust,eagle,logo,rings,flat,fog,lincoln
for c in 0.2 0.3; do python W2_widths/run.py $c classic 4000 $I; done
python W2_widths/run.py 0.3_0.15 bb 4000 $I
for c in 0.45 0.6; do python W2_widths/run.py $c classic 2000 $I; done
python W2_widths/run.py 0.6_0.2 bb 2000 $I
for c in 0.2_0.2 0.45_0.3 0.3_0.3; do python W2_widths/run.py $c two-tone 4000 $I; done
for c in 0.2_0.2 0.45_0.3 0.45_0.45; do python W2_widths/run.py $c two-tone 2000 $I; done
