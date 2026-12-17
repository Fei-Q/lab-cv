#!/usr/bin/env python3
"""One-command local demo setup. No GPU execution unless explicitly selected."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import venv

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--assets',type=Path,help='Authorized v5 or v4 data archive (otherwise auto-detect in assets/archives/ or legacy locations)')
    p.add_argument('--example',default='P4_VALID_0024_01',choices=['P4_VALID_0024_01','P4_VALID_0003_01','P4_VALID_0007_03','P4_VALID_0010_02'])
    p.add_argument('--mode',default='replay',choices=['replay','vlm','specialists_vlm'])
    p.add_argument('--data-root',type=Path,help='External asset root; default repository assets/')
    p.add_argument('--checkpoint',choices=['auto','E3','E5','custom'],default='auto')
    p.add_argument('--adapter',type=Path,help='Override checkpoint or adapter directory')
    p.add_argument('--config',type=Path,help='Optional local GPU/asset-path configuration')
    p.add_argument('--features',type=Path,help='Optional authorized I3D feature ZIP; stage to configured FineBio_data')
    p.add_argument('--current-env',action='store_true',help='Use current Python instead of creating CPU venv (required for GPU)')
    p.add_argument('--no-open',action='store_true',help='Do not automatically open browser')
    g=p.add_mutually_exclusive_group();g.add_argument('--view',action='store_true',help='Generate standalone replay viewers');g.add_argument('--check',action='store_true',help='Check asset readiness without models');g.add_argument('--test',action='store_true',help='Run CPU replay regression tests')
    a=p.parse_args()
    if sys.version_info<(3,10):p.error('Python 3.10+ required')
    if a.mode!='replay' and not a.current_env:p.error('GPU modes require --current-env in the existing compatible GPU environment; see GPU_SETUP.md')
    if a.mode!='replay' and (a.view or a.test):p.error('--view and --test are CPU replay only')
    if a.features and a.mode!='specialists_vlm':p.error('--features is only needed for GPU specialist mode')
    env=os.environ.copy()
    for key,val in [('LABCV_ASSETS',a.assets),('LABCV_CONFIG',a.config)]:
        if val:env[key]=str(val.expanduser().resolve())
    if a.data_root:env['LABCV_DATA_ROOT']=str(a.data_root.expanduser().resolve())
    if a.adapter:env['LABCV_ADAPTER']=str(a.adapter.expanduser().resolve())
    env['LABCV_CHECKPOINT']=a.checkpoint
    if a.features:env['LABCV_FEATURES']=str(a.features.expanduser().resolve())
    env.update(LABCV_EXAMPLE=a.example,LABCV_MODE=a.mode)
    if a.current_env:py=Path(sys.executable)
    else:
        import hashlib
        folder=ROOT/'.venv';py=folder/('Scripts/python.exe' if os.name=='nt' else 'bin/python')
        if not py.exists():venv.EnvBuilder(with_pip=True).create(folder)
        digest=hashlib.sha256((ROOT/'requirements-demo.txt').read_bytes()).hexdigest();stamp=folder/'.labcv_requirements_sha256'
        if not stamp.is_file() or stamp.read_text()!=digest:
            subprocess.run([str(py),'-m','pip','install','-r',str(ROOT/'requirements-demo.txt')],check=True,cwd=ROOT)
            stamp.write_text(digest)
    cmd=[str(py),str(ROOT/'demo_cli.py'),'--action','test' if a.test else 'view' if a.view else 'check' if a.check else 'notebook']
    if a.no_open:cmd.append('--no-open')
    raise SystemExit(subprocess.run(cmd,cwd=ROOT,env=env).returncode)
if __name__=='__main__':main()
