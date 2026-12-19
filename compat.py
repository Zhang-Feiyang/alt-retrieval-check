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
print("Scoped NumPy scalar + int64 dtype loading. Running unmodified rollout.py.")
with torch.serialization.safe_globals(allowed):
    runpy.run_path('rollout.py',run_name='__main__')
