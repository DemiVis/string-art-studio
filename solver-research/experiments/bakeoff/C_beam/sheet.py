import sys,os
sys.path.insert(0,'/home/user/string-art-studio/solver-research/experiments/bakeoff')
import numpy as np
from PIL import Image
from common import *
setup=SETUPS['classic']; phys=setup.physical(2000.0)
from dataclasses import replace
phys=replace(phys,eval_px=500)
def render(paths):
    lin=layers.simulate(paths,setup.nails,[[t] for t in setup.threads],[setup.board],phys,offset=setup.offset,angles=setup.angles())
    return layers.view(lin,phys,2000.0,board=[setup.board])[...,0]
rows=[]
for n in ['astronaut','cat','horse','coins']:
    ims=[]
    for m in ['greedy_stop','C_beam4']:
        z=np.load(f'{OUT}/{m}/classic_2000_{n}.npz'); p=[z[k].astype(np.int64) for k in z.files]
        ims.append(render(p))
    d=np.abs(ims[0]-ims[1])*5
    rows.append(np.hstack(ims+[np.clip(d,0,1)]))
a=np.clip(np.vstack(rows),0,1)**1.0
os.makedirs(f'{OUT}/C_beam',exist_ok=True)
Image.fromarray((a*255).astype(np.uint8)).resize((900,1200)).save(f'{OUT}/C_beam/contact.jpg',quality=80)
