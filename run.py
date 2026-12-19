"""Re-run ALT on CPU in a fresh output directory. No hosted services are updated."""
import argparse, datetime, hashlib, os, platform, shutil, subprocess, sys, urllib.request, zipfile
from pathlib import Path
ROOT=Path(__file__).resolve().parent
PIN="939ed620276f0088d7e86021dbf1bc37240f02e0"
SOURCE="https://codeload.github.com/StanfordMSL/alt/zip/"+PIN
MODEL="https://download.pytorch.org/models/resnet18-f37072fd.pth"
ARCHIVE_SHA="18c8037b7f78c7b8efed4ad4f563e18d6ae77114dd79dadc7f437158de29b107"
def validate(path,digest):
    with path.open('rb') as stream:
        if hashlib.file_digest(stream,'sha256').hexdigest()!=digest:
            raise ValueError("Unexpected SHA-256: "+str(path))
def fetch(url,local):
    if local.exists():return
    print('Downloading',url,flush=True)
    temp=local.with_suffix('.part')
    with urllib.request.urlopen(url,timeout=180) as stream,temp.open('wb') as part:
        shutil.copyfileobj(stream,part)
    temp.replace(local)
def main():
    opts=argparse.ArgumentParser()
    opts.add_argument('--cache',type=Path,default=ROOT/'cache')
    opts.add_argument('--time',action='store_true',help='also run the CPU benchmark')
    args=opts.parse_args()
    cache=args.cache.resolve()
    cache.mkdir(parents=True,exist_ok=True)
    archive=cache/'alt.zip'
    fetch(SOURCE,archive)
    validate(archive,ARCHIVE_SHA)
    work=cache/'inputs'
    with zipfile.ZipFile(archive) as source:
        for line in (ROOT/'files.sha256').read_text(encoding='utf-8').splitlines():
            digest,name=line.split('  ',1)
            path=(work/name).resolve()
            if not path.is_relative_to(work):raise ValueError(name)
            path.parent.mkdir(parents=True,exist_ok=True)
            if name.startswith('weights/'):
                fetch(MODEL,path)
            elif not path.exists():
                with source.open('alt-'+PIN+'/'+name) as src,path.open('xb') as target:
                    shutil.copyfileobj(src,target)
            validate(path,digest)
    print('Verified all inputs.',flush=True)
    out=ROOT/'runs'/datetime.datetime.now().strftime('%Y%m%d_%H%M%S_%f')
    out.mkdir(parents=True,exist_ok=False)
    env=dict(os.environ,TORCH_HOME=str(work/'weights'),OMP_NUM_THREADS='3',
             MKL_NUM_THREADS='3',PYTHONUTF8='1',CUDA_VISIBLE_DEVICES='')
    with (out/'session.log').open('x',encoding='utf-8') as log:
        def note(t):
            line=datetime.datetime.now().astimezone().isoformat(timespec='seconds')+' '+t
            print(line,flush=True);print(line,file=log,flush=True)
        note(platform.platform()+' '+sys.version+' '+PIN)
        def call(name,*cmd):
            note('python -u '+' '.join(str(v) for v in cmd))
            with (out/name).open('xb') as dst:
                proc=subprocess.run([sys.executable,'-u',*cmd],cwd=work,env=env,
                                    stdout=dst,stderr=subprocess.STDOUT)
            note(name+' exit='+str(proc.returncode))
            proc.check_returncode()
        call('versions.log','-c','import torch,torchvision,numpy,cv2,PIL,zarr;print([(m.__name__,m.__version__) for m in (torch,torchvision,numpy,cv2,PIL,zarr)])')
        call('rollout.log',ROOT/'compat.py')
        call('thresholds.log',ROOT/'thresholds.py',out/'cases.csv')
        if args.time:call('latency.log',ROOT/'time_alt.py',out/'latency.csv')
        note('Results: '+str(out))
if __name__=='__main__':main()
