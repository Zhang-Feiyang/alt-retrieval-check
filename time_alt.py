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
import sys, csv, cv2, PIL, torchvision, zarr, time, statistics, platform, datetime, contextlib, io
def now():
    print(datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).isoformat(timespec='seconds'))
now()
print("CPU microbenchmark on preloaded image pairs, not the paper's MIT.")
print(sys.version,platform.platform(),platform.machine(),torch.get_num_threads(),"threads")
for m in (torch,torchvision,np,cv2,PIL,zarr):
    print(m.__name__,m.__version__)
with torch.serialization.safe_globals(allowed):
    ns=runpy.run_path("rollout.py",run_name="alt_module")
fn=ns["realtime_rollout"]
fn.__globals__["similarity_threshold"]=0.75
print("device",ns['device'],"gamma",fn.__globals__['similarity_threshold'])
assert str(ns["device"])=='cpu'
poses=ns['get_poses']()
items=[(cv2.imread(f'InD_cases/hand{i}.jpg'),cv2.imread(f'InD_cases/eye{i}.jpg'),poses[i]) for i in range(31)]
vals=[]
print("warmup=1 x 31, timed=5 x 31. Wall clock: realtime_rollout incl. transforms, retrieval, Zarr action reads and string output to memory.")
with open(sys.argv[1],'x',encoding='utf-8-sig',newline='') as out:
    w=csv.writer(out)
    w.writerow(["round","sample","returned_episode","latency_ns"])
    for k in range(6):
        for i,item in enumerate(items):
            with contextlib.redirect_stdout(io.StringIO()):
                t=time.perf_counter_ns()
                ret=fn(*item)
                dt=time.perf_counter_ns()-t
            assert int(ret[1])==i and tuple(ret[0].shape)==(30,7)
            if k:
                w.writerow([k,i,int(ret[1]),dt])
                vals.append(dt/1e6)
        print(k,"completed", statistics.mean(vals[-31:]) if k else 'warmup')
print("n, unit ms, mean, median, p95 (numpy linear)",len(vals),statistics.mean(vals),statistics.median(vals),np.percentile(vals,95))
now()
