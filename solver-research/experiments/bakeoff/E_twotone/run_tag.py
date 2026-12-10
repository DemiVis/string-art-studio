import os, sys, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from clg import *
from common import *
# usage: run_tag.py tag kwjson images budgets [setup]
if __name__ == '__main__':
    tag = sys.argv[1]; kw = json.loads(sys.argv[2]); imgs = sys.argv[3].split(','); bs = tuple(int(b) for b in sys.argv[4].split(','))
    setup_key = sys.argv[5] if len(sys.argv) > 5 else 'two-tone'
    rows = run_method(make_fn(**kw), tag, imgs, bs, setup_key, jobs=1)
    print(compare(rows))
