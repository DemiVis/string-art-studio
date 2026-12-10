while pgrep -f dev_split.sh >/dev/null; do sleep 10; done
I=astronaut,cat,horse,coins
for b in 4000 2000; do for c in 0.2_0.2 0.3_0.3 0.45_0.45 0.3_0.2 0.2_0.3 0.45_0.2 0.2_0.45 0.45_0.3 0.3_0.45; do python W2_widths/run.py $c two-tone $b $I; done; done
