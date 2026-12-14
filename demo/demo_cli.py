#!/usr/bin/env python3
"""Internal launcher actions, after dependency installation."""
import argparse, html, os, subprocess, sys, webbrowser
from pathlib import Path
from labcv_demo.config import config,gpu_paths,missing_paths
from labcv_demo.replay import CASES,available_cases,stage_inputs,load_example,replay,results_archive
from labcv_demo.media import source_path,make_preview
from labcv_demo.viewer import render_html

ROOT=Path(__file__).resolve().parent

def main():
    p=argparse.ArgumentParser();p.add_argument('--action',choices=['notebook','view','check','test'],required=True);p.add_argument('--no-open',action='store_true');a=p.parse_args()
    cfg=config(ROOT);assets=stage_inputs(ROOT);example=os.environ.get('LABCV_EXAMPLE','P4_VALID_0024_01');mode=os.environ.get('LABCV_MODE','replay')
    _,meta,_=load_example(assets,example)
    if meta.get('replay_only') and mode!='replay':raise SystemExit('The epoch-3 demo example is replay-only; GPU mode uses the epoch-5 checkpoint.')
    features=os.environ.get('LABCV_FEATURES')
    if features:
        from prepare_assets import stage_features
        stage_features(Path(features),cfg['finebio_data'])
    print('Authorized assets:',assets)
    for case,label in available_cases(assets).items():
        d,m,_=load_example(assets,case);preview=d/'clip_preview.mp4';source=source_path(cfg['media_root'],m['recording'])
        print(f'{label}: predictions ready; video '+('ready' if preview.is_file() else 'source available' if source else 'not staged'))
    print('Full validation replay:', 'available' if results_archive(ROOT,assets) else 'archive missing (optional)')
    if mode!='replay':
        missing=missing_paths(gpu_paths(cfg,meta['recording'],mode))
        if missing:
            print('GPU prerequisites missing:')
            for k,v in missing.items():print(f'  {k}: {v}')
            print('Set config.local.json or --config; see GPU_SETUP.md. No models executed.')
            if a.action!='check':raise SystemExit(2)
            return
        if 'HF_HOME' not in os.environ and cfg['hf_home'].is_dir():os.environ['HF_HOME']=str(cfg['hf_home'])
        print('GPU paths found; model/runtime/hash validation still required.')
    if a.action=='check':return
    if a.action=='test':
        subprocess.run([sys.executable,str(ROOT/'test_demo.py')],cwd=ROOT,check=True);return
    if a.action=='notebook':
        cmd=[sys.executable,'-m','notebook','LabCV_demo.ipynb','--ip=127.0.0.1']
        if a.no_open:cmd.append('--no-browser')
        subprocess.run(cmd,cwd=ROOT,check=True);return
    # No models are executed in this branch. Export one static page per example.
    out=ROOT/'demo_viewers';out.mkdir(exist_ok=True)
    rows=[]
    staged=available_cases(assets)
    for case,label in CASES.items():
        if case not in staged:
            message='Example 4 is not staged. Supply the v5 archive using --assets /absolute/path/to/LabCV_demo_assets_private_v5.zip.'
            print(message)
            rows.append(f'<li>{html.escape(label)} <small>{html.escape(message)}</small></li>')
            continue
        d,m,x=load_example(assets,case);b,e,r=replay(d);preview=d/'clip_preview.mp4';source=source_path(cfg['media_root'],m['recording'])
        if not preview.is_file() and source:make_preview(source,preview,m)
        target=out/f'{case}_replay.html';target.write_text(render_html(m,x,b,e,r,preview if preview.is_file() else None,mode='CPU replay',correction_consistency=(e.get('correction_score',{}).get('consistency') or {}).get('consistent')),encoding='utf-8')
        rows.append(f'<li><a href="{target.name}">{html.escape(label)}</a> <small>{"Video available" if preview.is_file() else "Timeline only; authorized source video required"}</small></li>')
    index=out/'index.html';index.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><title>LabCV demonstration examples</title><style>body{font:18px system-ui;max-width:760px;margin:5rem auto;padding:1rem;color:#213047}li{margin:1.5rem 0}small{display:block;color:#59697b}</style><h1>LabCV demonstration examples</h1><p>Inspect genuine saved predictions from selected FineBio validation windows (three epoch-5 examples and, when staged, the epoch-3 demo example). No models were executed in this replay. Results are annotation agreement, not independently verified visual truth.</p><ol>'+''.join(rows)+'</ol><p>Private research data; distribute only with applicable permission.</p></html>',encoding='utf-8')
    print(f'Generated {len(staged)} of {len(CASES)} example pages.')
    print('Open in browser:',index)
    if 'P4_VALID_0010_02' in staged:print('Example 4:',out/'P4_VALID_0010_02_replay.html')
    if not a.no_open:webbrowser.open(index.resolve().as_uri())
if __name__=='__main__':main()
