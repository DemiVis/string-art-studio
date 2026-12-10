I=astronaut,cat,horse,coins
for c in 0.45 0.6; do python W2_widths/run.py $c classic 4000 $I; done
for b in 2000 4000; do for c in 0.45_0.15 0.3_0.15 0.6_0.2 0.45_0.2 0.6_0.15; do python W2_widths/run.py $c bb $b $I; done; done
python W2_widths/run.py 0.15 classic 4000 $I
