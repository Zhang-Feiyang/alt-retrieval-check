"""Run the unmodified rollout.py with scoped NumPy support for PyTorch."""
import hashlib, runpy, os
from pathlib import Path
import numpy as np
import torch
def check(path, expected):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest()!=expected:
        raise RuntimeError("Unexpected input file: "+str(path))
check("rollout.py","f59f3376a6027c6a88c9e7b5137e44bf472fe004ad403a804a0ee8e04a89c4f9")
check("fusion_encoder_contrastive.pth","84d8c914e8f88024c178acd2f9c19f6607c237511679f98a963011b829f335c2")
check("traj_database.pt","757eba75f9ddad6faf402927ef405bcaefe9037e9c2e835eba3e0dccca0a3598")
os.environ["TORCH_FORCE_WEIGHTS_ONLY_LOAD"]="1"
allowed=[(np._core.multiarray.scalar,"numpy.core.multiarray.scalar"),np.dtype, np.dtypes.Int64DType]
import csv, sys, datetime
import cv2
print("Supplementary check: unmodified realtime_rollout, no robot, all inputs from author repo.")
print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
with torch.serialization.safe_globals(allowed):
    ns=runpy.run_path("rollout.py", run_name="alt_module")
poses=ns['get_poses']()
call=ns['realtime_rollout']
with open(sys.argv[1], 'x', encoding='utf-8-sig', newline='') as out:
    data=csv.writer(out)
    data.writerow(['threshold','group','index','expected_episode','returned_episode','outcome'])
    rows=[]
    for gamma in (0.5,0.75,0.9):
        call.__globals__['similarity_threshold']=gamma
        for group,n,ext in [('InD_cases',31,'jpg'),('OoD_cases',8,'png')]:
            print(f"threshold={gamma} {group} n={n}")
            counts={'correct':0,'wrong':0,'flagged':0}
            for i in range(n):
                hand,eye=[cv2.imread(f'{group}/{name}{i}.{ext}') for name in ('hand','eye')]
                if hand is None or eye is None: raise FileNotFoundError((group,i))
                expected=i if group=='InD_cases' else 5
                print(f'case {i} target {expected}',end='  ')
                ret=call(hand,eye,poses[i])
                if isinstance(ret,tuple):
                    trajectory,episode=ret
                    assert tuple(trajectory.shape)==(30,7)
                    outcome='correct' if int(episode)==expected else 'wrong'
                else:
                    assert isinstance(ret,torch.Tensor) and tuple(ret.shape)==(7,) and torch.equal(ret,ns['get_safety_position']())
                    outcome,episode='flagged',''
                counts[outcome]+=1
                data.writerow([gamma,group,i,expected,episode,outcome])
            assert sum(counts.values())==n
            rows.append((gamma,group,n,*counts.values()))
print("threshold  dataset     n  correct  wrong  flagged")
for g,group,n,c,w,f in rows:print(f'{g:9.2f}  {group:<9} {n:3} {c:8} {w:6} {f:8}')
print(datetime.datetime.now().astimezone().isoformat(timespec='seconds'))
