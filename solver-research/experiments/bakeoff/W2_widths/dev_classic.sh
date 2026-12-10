for b in 2000 4000; do for c in 0.2 0.3 0.45 0.6 0.45_0.15 0.3_0.15 0.45_0.2 0.6_0.2 0.15 0.3_0.2; do
python W2_widths/run.py $c classic $b astronaut,cat,horse,coins; done; done
