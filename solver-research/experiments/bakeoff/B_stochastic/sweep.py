"""python sweep.py <T0> <T1> <secs,secs,..> [images,..] [start] [use_real]  -- DEV anytime curve at 2000 lines"""
import sys, time, json
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff')
sys.path.insert(0, '/home/user/string-art-studio/solver-research/experiments/bakeoff/B_stochastic')
from common import *
import methods
T0, T1 = float(sys.argv[1]), float(sys.argv[2])
secs = [float(s) for s in sys.argv[3].split(',')]
imgs = sys.argv[4].split(',') if len(sys.argv) > 4 else DEV
start = sys.argv[5] if len(sys.argv) > 5 else 'stop'
real = bool(int(sys.argv[6])) if len(sys.argv) > 6 else False
setup = SETUPS['classic']
for name in imgs:
    img = testset.load(name)
    for s in secs:
        t = time.time()
        fn = methods.make(s, T0, T1, start=start, use_real=real, cap=bool(int(sys.argv[7])) if len(sys.argv)>7 else False, resync_s=float(sys.argv[8]) if len(sys.argv)>8 else 6.0)
        p = fn(img, setup, 2000)
        r = score(p, setup, name)
        print(json.dumps(dict(T0=T0, T1=T1, secs=s, img=name, start=start, real=real, chords=r['lines'], dL2=round(r['dL_2m'], 3), ssim=round(r['ms_ssim_2m'], 4), wall=round(time.time() - t, 1))), flush=True)
