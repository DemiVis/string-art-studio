I=astronaut,cat,horse,coins
for b in 2000 4000; do for c in 0.45_0.15:s0.5 0.15_0.45:s0.5 0.3_0.15:s0.5 0.15_0.3:s0.5; do python W2_widths/run.py $c bb $b $I; done; done
