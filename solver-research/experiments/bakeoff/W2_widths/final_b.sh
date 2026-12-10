I=astronaut,cat,horse,coins,cameraman,bust,eagle,logo,rings,flat,fog,lincoln
python W2_widths/run.py 0.3_0.3 two-tone 4000 $I
for c in 0.2_0.2 0.45_0.3 0.45_0.45; do python W2_widths/run.py $c two-tone 2000 $I; done
