#!/usr/bin/env python3
"""Lab-CV v2.10: Blackwell (cu128) VM-side orchestrator for the integrated Dec 1 datasets.

No cloud provisioning, specialist reruns, changes to repository code, or test-split
access. Run only after approving the GPU allocation. `pilot` runs P0 and frozen
inspection baselines; `full` requires actual review decisions, produces releases,
then runs matched baselines, T0 and M1. See --help and the accompanying guide.
"""
import argparse
from collections import Counter
from datetime import datetime, timezone
import getpass
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import random
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
import zipfile
import math
from labcv_overlay import make_overlay
from labcv_training_control import composite_score, warm_start_lineage
from labcv_epoch_backup import EpochUploader, final_files, STATE

COMMIT = '16966430d03ee0e7e9fe79dbade8bdcfc6b7befd'
MODEL = 'Qwen/Qwen3-VL-4B-Instruct'
MODEL_REV = 'b5de4d4fe33c25175f7c795d8926a4915d264377'
INTEGRATION = 'v2_outputs/labcv_v2.10_cpu_integration/20261201T180949Z'
ARCHIVES = {
    'train': ('train500_inspection.zip', 'train500', 'dbd919fd77ba92062213cfd0c217b0776c3e25cd5c133da036bb311421da1c49'),
    'valid': ('valid74_inspection.zip', 'valid74', 'd7c626c17c7e9508d3dcd636bdb0acac6977018e9f97644d9db0b244805118e9'),
}
VOCAB_REL = 'FineBio_data/annotations/finebio_vocabulary_v1.json'
MEDIA = {'train': 'FineBio_data/videos_fpv/videos_fpv_train',
         'valid': 'FineBio_data/videos_fpv/videos_fpv_valid',
         'image': 'FineBio_data/object_detection_images'}
COUNTS = {'train': dict(zip('ABCDEF', (50, 75, 75, 75, 150, 75))),
          'valid': dict(zip('ABCDEF', (10, 10, 10, 10, 24, 10)))}
CORE = ('examples.jsonl', 'evidence_records.jsonl', 'source_manifest.json')


def require(ok, msg):
    if not ok:
        raise RuntimeError(msg)


def absolute(value):
    p = Path(value).expanduser()
    if not p.is_absolute():
        raise argparse.ArgumentTypeError('Use an absolute path: ' + str(p))
    return p.resolve()


def load(path):
    return json.loads(Path(path).read_text())


def dump(path, obj):
    Path(path).write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')


def rows(path):
    with Path(path).open() as f:
        return [json.loads(line) for line in f if line.strip()]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def canonical_hash(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, ensure_ascii=False,
                                    separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def table(path, key):
    data = rows(path)
    d = {r[key]: r for r in data}
    require(len(d) == len(data), f'Duplicate {key} in {path}')
    return d


def safe_name(name):
    require(isinstance(name, str) and name == Path(name).name and name not in ('', '.', '..')
            and '\n' not in name and '\r' not in name and '\\' not in name, f'Invalid media basename: {name!r}')
    return name


def dataset(root, split):
    es = table(root / 'examples.jsonl', 'example_id')
    rs = table(root / 'evidence_records.jsonl', 'record_id')
    require(Counter(e['family'] for e in es.values()) == COUNTS[split], f'Unexpected {split} family counts')
    require(all(e['split'] == split and rs[e['record_id']]['split'] == split for e in es.values()), 'Split mismatch')
    require(load(root / 'source_manifest.json')['split'] == split, 'Manifest split mismatch')
    return es, rs


def group(e):
    return ('F_' + e['variant']) if e['family'] == 'F' else e['family']


def visual_estimate(r):
    v = r['visual']; c = v['config']; n = len(v.get('frames', []))
    return (c['width'] // 32) * (c['height'] // 32) * (1 if v['kind'] == 'image' else (n + 1) // 2)


def smoke_ids(es, rs):
    # Shape-based, not model-score/reference-correctness based.
    groups = ['A', 'B', 'C', 'D', 'E', 'F_local', 'F_global']
    result = []
    for g in groups:
        ids = [k for k, e in es.items() if group(e) == g]
        if ids:
            result.append(min(ids, key=lambda k: (-visual_estimate(rs[es[k]['record_id']]), k)))
    require({es[k]['family'] for k in result} == set('ABCDEF'), 'Smoke set lacks a task family')
    return result


def t0_ids(es):
    # Fixed seed, eight per family (48). Select only after all 500 are released.
    rng = random.Random(42)
    return [k for g in 'ABCDEF' for k in rng.sample(sorted(k for k, e in es.items() if e['family'] == g), 8)]


class Run:
    def __init__(self, a):
        self.a = a
        self.root = a.work_root
        self.root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S%fZ')
        self.out = self.root / 'runs' / stamp
        self.out.mkdir(parents=True, exist_ok=False)
        self.logs = self.out / 'logs'; self.logs.mkdir()
        for n in ('labcv_v210_gpu_run.py','labcv_overlay.py','labcv_training_control.py','labcv_visual_cache.py','labcv_epoch_backup.py','labcv_semantic_eval.py'):
            shutil.copyfile(Path(__file__).with_name(n),self.out/n)
        self.repo = a.repo or self.root / 'repo'
        self.q = self.repo / 'scripts/labcv_pipeline/qwen'
        self.env = dict(os.environ, HF_HOME=str(self.root / 'hf_cache'), PYTHONUNBUFFERED='1')
        self.env.pop('GITHUB_TOKEN', None)
        self.env.pop('LABCV_EPOCH_BACKUP', None)
        for key in ('LABCV_RGB_CACHE','LABCV_RGB_CACHE_BYTES','LABCV_RGB_CACHE_RESERVE_BYTES'):
            self.env.pop(key,None)
        if a.cache_gib:
            self.env.update(LABCV_RGB_CACHE=str(self.root/'cache'/'decoded_rgb'), LABCV_RGB_CACHE_BYTES=str(a.cache_gib*2**30), LABCV_RGB_CACHE_RESERVE_BYTES=str(35*2**30))
        if a.gpu is not None:
            self.env['CUDA_VISIBLE_DEVICES'] = a.gpu
        self.py = (a.venv or self.root / 'env_qwen_v210_blackwell_cu128') / 'bin/python'
        self.rclone = shutil.which('rclone')
        if a.drive_root:
            require(self.rclone, 'rclone is not installed/configured on this VM')
        self.vocab = self.root / 'source/finebio_vocabulary_v1.json'
        self.config = self.out / 'train_config.json'
        self.drafts = {}
        self.media = {}
        self.status = {'mode': a.mode, 'code_commit': COMMIT, 'model': MODEL,
                       'model_revision': a.revision, 'run_root': str(self.out), 'completed': [], 'rgb_cache_gib': a.cache_gib, 'optimizer': 'adamw_8bit_nonpaged'}
        self.persist_status()

    def persist_status(self):
        dump(self.out / 'workflow_status.json', self.status)

    def command(self, label, args, *, env=None, cwd=None, record=True):
        args = [str(x) for x in args]
        print(f'\n[{label}] {shlex.join(args)}', flush=True)
        log = self.logs / (label + '.txt')
        require(not log.exists(), f'Log already exists: {log}')
        with log.open('w') as f:
            p = subprocess.Popen(args, cwd=str(cwd or self.root), env=env or self.env,
                                 stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1)
            for line in p.stdout:
                print(line, end='', flush=True); f.write(line); f.flush()
            rc = p.wait()
        require(rc == 0, f'{label} failed (exit {rc}); see {log}')
        if record:
            self.status['completed'].append(label); self.persist_status()

    def capture(self, args, *, env=None):
        return subprocess.check_output([str(x) for x in args], env=env or self.env, text=True).strip()

    def qcmd(self, label, name, args):
        self.command(label, [self.py, self.q / name, *args], cwd=self.q)

    def checkout(self):
        git = shutil.which('git'); require(git, 'git is required')
        if not (self.repo / '.git').is_dir():
            self.repo.mkdir(parents=True, exist_ok=True)
            require(not any(self.repo.iterdir()), f'Nonempty non-repository directory: {self.repo}')
            self.command('git_init', [git, 'init', self.repo])
            self.command('git_remote', [git, '-C', self.repo, 'remote', 'add', 'origin', 'https://github.com/Fei-Q/lab-cv.git'])
        prefix = [git, '-C', str(self.repo)]
        require(not self.capture(prefix + ['status', '--porcelain', '--untracked-files=no']), 'Repository has tracked edits; use a clean checkout')
        exists = subprocess.run(prefix + ['cat-file', '-e', COMMIT + '^{commit}'], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL).returncode == 0
        if not exists:
            env = dict(self.env)
            # Existing credential helper/SSH configuration can be used; optional token is never placed in URL/logs.
            token = os.environ.get('GITHUB_TOKEN')
            if not token and sys.stdin.isatty():
                token = getpass.getpass('Read-only GitHub token (blank uses configured credentials): ')
            if token:
                with tempfile.TemporaryDirectory(dir=self.root) as d:
                    ask = Path(d) / 'askpass.sh'
                    ask.write_text('#!/bin/sh\ncase "$1" in *Username*) printf "%s\\n" x-access-token;; *) printf "%s\\n" "$LABCV_GIT_TOKEN";; esac\n')
                    ask.chmod(0o700)
                    env.update(GIT_ASKPASS=str(ask), GIT_TERMINAL_PROMPT='0', LABCV_GIT_TOKEN=token)
                    self.command('git_fetch', prefix + ['-c', 'credential.helper=', 'fetch', '--depth=1', 'origin', COMMIT], env=env)
            else:
                self.command('git_fetch', prefix + ['fetch', '--depth=1', 'origin', COMMIT], env=env)
        head = subprocess.run(prefix + ['rev-parse', '--verify', 'HEAD'], capture_output=True, text=True)
        if head.returncode or head.stdout.strip() != COMMIT:
            self.command('git_checkout', prefix + ['checkout', '--detach', COMMIT])
        require(self.capture(prefix + ['rev-parse', 'HEAD']) == COMMIT and self.q.is_dir(), 'Wrong code revision')
        cfg = load(self.q / 'train_config.json')
        require(cfg['accumulation'] == 8 and cfg['stages']['M1'] == {'examples': 500, 'epochs': 3}, 'Unexpected pinned training config')
        cfg['max_tokens'] = self.a.max_tokens
        cfg['attention'] = self.a.attention
        cfg['optimizer'] = 'adamw_8bit_nonpaged'
        cfg['stages']['M1']['epochs'] = self.a.epochs
        dump(self.config, cfg)
        # Keep original Git checkout clean; record exact modified executable sources.
        self.q = make_overlay(self.q, self.out/'qwen_code')
        self.status['execution_code_sha256'] = {n:sha(self.q/n) for n in ('train.py','infer.py','labcv_training_control.py','modeling.py','data.py','evaluate.py','release_dataset.py','labcv_visual_cache.py','labcv_epoch_backup.py','labcv_semantic_eval.py')}
        self.persist_status()

    def source(self, rel):
        require(not rel.startswith('/') and '..' not in PurePosixPath(rel).parts, 'Invalid source relative path')
        return str(self.a.local_lab_root / rel) if self.a.local_lab_root else self.a.drive_root.rstrip('/') + '/' + rel

    def get_file(self, rel, dst, expected=None):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.is_file():
            tmp = dst.with_name(dst.name + '.partial')
            require(not tmp.exists(), f'Partial transfer exists: {tmp}; inspect/remove it before rerun')
            if self.a.local_lab_root:
                shutil.copyfile(self.source(rel), tmp)
            else:
                subprocess.run([self.rclone, 'copyto', self.source(rel), str(tmp), '--progress'], check=True, env=self.env)
            if expected:
                require(sha(tmp) == expected, f'Checksum mismatch: {tmp}')
            tmp.rename(dst)
        if expected:
            require(sha(dst) == expected, f'Checksum mismatch: {dst}')

    def unpack(self, src, split):
        _, dirname, expected = ARCHIVES[split]
        require(sha(src) == expected, f'Archive hash mismatch: {src}')
        dst = self.out / 'inspection' / dirname
        dst.mkdir(parents=True, exist_ok=False)
        with zipfile.ZipFile(src) as z:
            for m in z.infolist():
                p = PurePosixPath(m.filename)
                require(not p.is_absolute() and '..' not in p.parts and p.parts and p.parts[0] == dirname
                        and not stat.S_ISLNK(m.external_attr >> 16), f'Unexpected ZIP entry: {m.filename}')
                if m.is_dir():
                    continue
                target = dst.joinpath(*p.parts[1:]); target.parent.mkdir(parents=True, exist_ok=True)
                with z.open(m) as i, target.open('xb') as o:
                    shutil.copyfileobj(i, o)
        checks = load(dst / 'SHA256SUMS.json')
        for name, h in checks.items():
            p = PurePosixPath(name)
            require(not p.is_absolute() and '..' not in p.parts and sha(dst.joinpath(*p.parts)) == h, f'Invalid dataset member: {name}')
        dataset(dst, split)
        return dst

    def data_setup(self):
        for s, (name, _, expected) in ARCHIVES.items():
            archive = self.root / 'inputs' / name
            self.get_file(INTEGRATION + '/' + name, archive, expected)
            self.drafts[s] = self.unpack(archive, s)
        report = self.root / 'inputs/train_after.json'
        # Small report is checked against the actual immutable integrated draft and P0 IDs.
        self.get_file(INTEGRATION + '/train_after.json', report)
        p0 = load(report)
        require(p0['split'] == 'train' and p0['input_verified_examples'] == 500 and not p0['blocker_counts'], 'Train preflight did not pass')
        require(p0['dataset_hashes'] == {n: sha(self.drafts['train']/n) for n in CORE}, 'Preflight report does not bind to integrated train draft')
        proposal = p0['p0_proposal']
        require(proposal['all_selected_inputs_verified'] and not proposal['blocking_ids'], 'Invalid prior P0 proposal')
        self.p0 = proposal['proposed_ids']
        te, tr = dataset(self.drafts['train'], 'train')
        ve, vr = dataset(self.drafts['valid'], 'valid')
        require(6 <= len(self.p0) <= 12 and len(set(self.p0)) == len(self.p0) and set(self.p0) <= set(te) and
                {te[k]['family'] for k in self.p0} == set('ABCDEF'), 'Bad P0 IDs')
        self.ids = {'train': sorted(te), 'valid': sorted(ve), 'p0': self.p0,
                    'smoke_valid': smoke_ids(ve, vr), 't0': t0_ids(te)}
        if self.a.mode=='exploratory':
            self.ids['train']=[k for k in self.ids['train'] if te[k]['family']!='D' and te[k]['supervision']['status']=='annotation_grounded_not_visually_reviewed']
        for k, ids in self.ids.items():
            dump(self.out / (k + '_ids.json'), ids)
        # Original metadata hash is carried by both integrated manifests.
        hs = {load(self.drafts[s] / 'source_manifest.json')['metadata_sources']['finebio_vocabulary_v1.json'] for s in self.drafts}
        require(len(hs) == 1, 'Vocabulary differs between splits')
        self.get_file(VOCAB_REL, self.vocab, hs.pop())
        wanted = {'train': self.ids['train'] if self.a.mode in ('full','train','exploratory') else self.ids['p0'],
                  'valid': self.ids['smoke_valid'] if self.a.mode == 'smoke' else self.ids['valid']}
        names = {k: set() for k in MEDIA}
        for s, (es, rs) in [('train',(te,tr)), ('valid',(ve,vr))]:
            for k in wanted[s]:
                v = rs[es[k]['record_id']]['visual']
                names[s if v['kind'] == 'video' else 'image'].add(safe_name(v['source_file']))
        dump(self.out/'media_inventory.json', {s:sorted(v) for s,v in names.items()})
        self.stage_media(names)
        self.status['dataset_hashes'] = {s:{n:sha(d/n) for n in CORE} for s,d in self.drafts.items()}
        self.status['completed'].append('integrated_data_staged'); self.persist_status()

    def released_data_setup(self):
        """Explicit supplied released datasets for continuation or exact resumption.
        Never creates a release or silently accepts new supervision."""
        inputs = {'train':self.a.train_release,'valid':self.a.valid_release}
        # Copy only immutable release artifacts to run storage so the exact inputs are retained.
        official=load(self.repo/'scripts/labcv_pipeline/cv/dense_v1/dense_manifest.json')
        result={}; names={k:set() for k in MEDIA}; self.ids={}; hs=set(); all_counts={}
        for split,src in inputs.items():
            dst=self.out/(split+'_released');dst.mkdir()
            for n in (*CORE,'plan.json','released_ids.json','release_manifest.json','review_manifest.json','review_receipts.jsonl','processor_audit.json','slot_status.jsonl','review_queue.jsonl'):
                if (src/n).is_file():shutil.copyfile(src/n,dst/n)
            receipt=load(dst/'release_manifest.json');es=table(dst/'examples.jsonl','example_id');rs=table(dst/'evidence_records.jsonl','record_id')
            ids=sorted(receipt['released_ids']); allowed={r['video_id'] for r in official['splits'][split]}
            require(receipt['status']=='released' and receipt['split']==split and ids and len(set(ids))==len(ids) and set(ids)<=set(es),f'{split}: invalid released IDs')
            require(receipt['dataset_hashes']=={n:sha(dst/n) for n in CORE},f'{split}: release hash mismatch')
            require(receipt['review_receipts_sha256']==sha(dst/'review_receipts.jsonl') and receipt['processor_report_sha256']==sha(dst/'processor_audit.json'),f'{split}: release review/processor hash mismatch')
            require(receipt['model_revision']==self.a.revision and receipt['max_tokens']==self.a.max_tokens and receipt['max_new_tokens']==self.a.max_new_tokens,f'{split}: model or budget mismatch')
            require(load(dst/'source_manifest.json')['split']==split and all(r['split']==split and r['video_id'] in allowed for r in rs.values()) and all(e['split']==split and e['record_id'] in rs for e in es.values()),f'{split}: official split mismatch')
            counts=Counter(es[k]['family'] for k in ids);require(set(counts)==set('ABCDEF'),f'{split}: all six task families required')
            if split=='valid':
                require(counts==COUNTS['valid'] and set(ids)==set(es),'Use the fixed complete released 74-example validation set for this continuation runner')
            else:
                require(all(es[k]['eligibility']['sft_ready'] and es[k]['supervision']['status']!='review_required' and (es[k]['family']!='D' or es[k]['supervision']['status']=='human_verified') for k in ids),'Unreleased or unreviewed training example')
            for k in ids:
                v=rs[es[k]['record_id']]['visual'];names[split if v['kind']=='video' else 'image'].add(safe_name(v['source_file']))
            self.ids[split]=ids; dump(self.out/(split+'_ids.json'),ids);all_counts[split]=dict(counts)
            hs.add(receipt['vocab_sha256']);result[split]=dst
        require(len(hs)==1,'Train/validation vocabulary mismatch');self.get_file(VOCAB_REL,self.vocab,hs.pop())
        cfg=load(self.config);cfg['stages']['M1']={'examples':len(self.ids['train']),'epochs':self.a.epochs,'family_counts':all_counts['train']}
        if self.a.resume_checkpoint:
            # Same manifest means same ID ordering, optimizer schedule and lineage. Do not reset schedule.
            old=load(self.a.resume_checkpoint/'run_manifest.json')
            require(old['stage']=='M1' and set(old['ids'])==set(self.ids['train']),'Exact resume requires the same released training IDs')
            require(old['config']['stages']['M1']['epochs']==self.a.epochs,'Exact resume requires original epoch horizon')
            require(old['config']['max_tokens']==self.a.max_tokens and old['config']['attention']==self.a.attention,'Exact resume requires original token/attention settings')
            require(old['config'].get('optimizer')=='adamw_8bit_nonpaged','Resume requires same optimizer')
            cfg=old['config'];self.ids['train']=old['ids'];dump(self.out/'train_ids.json',self.ids['train'])
            policy=old['monitor_policy'];require(set(policy['ids'])==set(self.ids['valid']),'Exact resume requires same validation IDs')
            self.ids['valid']=policy['ids'];dump(self.out/'valid_ids.json',self.ids['valid'])
        elif self.a.warm_start:
            lineage=warm_start_lineage(self.a.warm_start,self.a.revision,cfg,self.vocab)
            self.status['warm_start']=lineage
            # Audit identifier overlap, not an assertion of identical examples across versions.
            parent=load(self.a.warm_start/'run_manifest.json');self.status['parent_id_overlap']=len(set(parent['ids'])&set(self.ids['train']))
            self.status['warm_start_note']='Include prior examples in the expanded reviewed dataset where appropriate. ID overlap alone does not establish identical examples.'
        dump(self.config,cfg);dump(self.out/'media_inventory.json',{s:sorted(v) for s,v in names.items()})
        self.stage_media(names);self.status['family_counts']=all_counts
        self.status['dataset_hashes']={s:{n:sha(d/n) for n in CORE} for s,d in result.items()};self.persist_status()
        return result

    def stage_media(self, names):
        pending = []
        for k, rel in MEDIA.items():
            target = self.a.local_lab_root / rel if self.a.local_lab_root else self.root / 'media' / k
            self.media[k] = target
            if self.a.local_lab_root:
                missing = [n for n in names[k] if not (target/n).is_file()]
                require(not missing, f'Missing media in {target}: {missing[:10]}')
                continue
            target.mkdir(parents=True, exist_ok=True)
            missing = sorted(n for n in names[k] if not (target/n).is_file())
            if not missing:
                continue
            filelist = self.out / ('transfer_' + k + '.txt'); filelist.write_text('\n'.join(missing) + '\n')
            size = json.loads(self.capture([self.rclone, 'size', self.source(rel), '--json', '--files-from-raw', filelist]))
            require(size['count'] == len(missing), f'Remote {k} inventory mismatch: {size}, requested {len(missing)}')
            pending.append((k, rel, target, filelist, size['bytes']))
        total = sum(x[-1] for x in pending)
        free = shutil.disk_usage(self.root).free
        print(f'New media transfer: {total/2**30:.2f} GiB; free working disk: {free/2**30:.2f} GiB', flush=True)
        require(free >= total + 35*2**30, 'Insufficient working disk (media plus 35 GiB environment/model/checkpoint headroom); enlarge disk, not reduce inputs')
        for k, rel, target, filelist, _ in pending:
            self.command('stage_' + k, [self.rclone, 'copy', self.source(rel), target, '--files-from-raw', filelist,
                                        '--transfers', '4', '--checkers', '8', '--immutable', '--stats', '30s'])
        for k, ns in names.items():
            require(all((self.media[k]/n).is_file() for n in ns), f'Incomplete {k} staging')

    def setup_env(self):
        for executable in ('ffmpeg', 'ffprobe', 'nvidia-smi'):
            require(shutil.which(executable), f'Missing {executable}; install VM prerequisites first')
        self.command('gpu_inventory', [shutil.which('nvidia-smi'), '--query-gpu=index,name,memory.total,memory.free,driver_version', '--format=csv'])
        if not self.py.is_file():
            system_py = self.a.python or next((Path(p) for name in ('python3.11','python3.10') if (p := shutil.which(name))), None)
            require(system_py, 'Install Python 3.10 or 3.11 (including venv) or pass --python')
            self.command('venv', [system_py, '-m', 'venv', self.py.parent.parent])
        if not (self.py.parent.parent / '.labcv_cu128_ready').is_file():
            self.command('pip_upgrade', [self.py, '-m', 'pip', 'install', '--upgrade', 'pip'])
            self.command('torch_install', [self.py, '-m', 'pip', 'install', 'torch==2.8.0', 'torchvision==0.23.0', '--index-url', 'https://download.pytorch.org/whl/cu128'])
            self.command('qwen_install', [self.py, '-m', 'pip', 'install', '-r', self.q / 'requirements-gpu.txt'])
        self.command('pip_check', [self.py, '-m', 'pip', 'check'])
        check = '''import sys, json, torch, torchvision, transformers, peft, accelerate, bitsandbytes
assert sys.version_info[:2] in ((3,10),(3,11)), sys.version
assert torch.__version__.split('+')[0]=='2.8.0' and torchvision.__version__.split('+')[0]=='0.23.0'
assert torch.version.cuda=='12.8', ('Expected cu128, got',torch.version.cuda)
assert transformers.__version__=='4.57.3' and peft.__version__=='0.18.0'
assert accelerate.__version__=='1.11.0' and bitsandbytes.__version__=='0.48.2'
assert torch.cuda.is_available() and torch.cuda.is_bf16_supported(), 'BF16 CUDA GPU required'
p=torch.cuda.get_device_properties(0)
# Exercise real kernels; an import or CUDA availability flag is insufficient.
a=torch.randn(128,128,device='cuda',dtype=torch.bfloat16)
assert torch.isfinite(a@a.T).all().item(), 'BF16 CUDA matmul failed'
q=bitsandbytes.nn.Linear4bit(128,128,bias=False,compute_dtype=torch.bfloat16,compress_statistics=True,quant_type='nf4').to('cuda')
x=a.detach().clone().requires_grad_(True)
y=q(x); y.float().square().mean().backward()
assert torch.isfinite(y).all().item() and x.grad is not None and torch.isfinite(x.grad).all().item(), 'NF4 forward/backward failed'
w=torch.nn.Parameter(torch.ones(262144,device='cuda',dtype=torch.float32)); opt=bitsandbytes.optim.AdamW8bit([w],lr=1e-3)
assert not opt.is_paged
w.square().mean().backward();opt.step();torch.cuda.synchronize()
assert torch.isfinite(w).all().item() and (w!=1).any().item(), 'AdamW8bit update failed'
print(json.dumps({'gpu':p.name,'vram_gib':p.total_memory/2**30,'visible_devices':torch.cuda.device_count(),'cuda':torch.version.cuda,'torch':torch.__version__,'capability':list(torch.cuda.get_device_capability(0)),'bf16_nf4_nonpaged_adamw_smoke':'passed'}))
'''
        self.command('cuda_environment', [self.py, '-c', check])
        info = json.loads((self.logs/'cuda_environment.txt').read_text().splitlines()[-1])
        self.status['hardware'] = info; self.persist_status()
        (self.py.parent.parent / '.labcv_cu128_ready').write_text('CUDA 12.8 kernel smoke passed\n')
        if info['vram_gib'] < 40:
            print('WARNING: less than 40 GiB on the selected single GPU. P0 may fail on long examples; do not reduce visual detail to make it fit.', flush=True)
        if self.a.attention == 'flash_attention_2':
            self.command('flash_attention_check', [self.py, '-c', 'import flash_attn; print(flash_attn.__version__)'])

    def common(self, s, d):
        return ['--dataset', d, '--vocab', self.vocab, '--video-dir', self.media[s], '--image-dir', self.media['image'], '--revision', self.a.revision]

    def train(self, stage, d, ids, *, probe=False, valid=None, warm_start=None, resume=None):
        out = self.out / stage
        args = ['--stage', stage, *self.common('train',d), '--ids', self.out/(ids+'_ids.json'), '--config', self.config, '--out', out]
        if probe:
            args += ['--allow-unreleased-probe']
        if self.a.mode=='exploratory' and stage in ('T0','M1'):
            args += ['--exploratory-annotation-only']
        if stage=='M1':
            require(valid is not None,'M1 requires released validation')
            args += ['--validation-dataset',valid,'--validation-video-dir',self.media['valid'],'--validation-image-dir',self.media['image'],
                     '--validation-ids',self.out/'valid_ids.json','--validation-max-new-tokens',str(self.a.max_new_tokens),
                     '--patience',str(self.a.patience),'--min-delta',str(self.a.min_delta)]
            if self.a.validation_loss:args += ['--validation-loss']
            if warm_start:args += ['--warm-start',warm_start]
            if resume:args += ['--resume',resume]
        uploader=None
        if stage=='M1' and self.a.backup and not self.a.no_epoch_backup:
            shutil.copyfile(self.vocab,self.out/self.vocab.name)
            remote=self.a.backup.rstrip('/')+'/'+self.out.name
            uploader=EpochUploader(self.out,remote,self.rclone or 'rclone',self.env)
            self.env['LABCV_EPOCH_BACKUP']='1'
            uploader.start()
        try:
            self.qcmd(stage, 'train.py', args)
        finally:
            self.env.pop('LABCV_EPOCH_BACKUP',None)
            if uploader is not None:
                uploader.close()
                self.status['epoch_backup']=uploader.status
                self.persist_status()
        completion = load(out/'completed.json')
        require(completion['stage'] == stage and completion['nonzero_lr_update_changed_weights'], f'{stage} did not complete a real optimizer update')
        if stage == 'P0':
            require((out/'reload_probe.json').is_file() and completion['updates'] == len(self.p0), 'Incomplete P0')
            mb = rows(out/'microbatches.jsonl')
            self.status['p0_peak_allocated_gib'] = max(x['peak_allocated_bytes'] for x in mb)/2**30
            self.status['p0_peak_reserved_gib'] = max(x['peak_reserved_bytes'] for x in mb)/2**30
            self.persist_status()
        return out

    def infer(self, condition, s, d, ids, label, *, inspection=False, adapter=None):
        out = self.out / label
        args = ['--condition', condition, *self.common(s,d), '--split', s, '--ids', self.out/(ids+'_ids.json'),
                '--max-tokens', str(self.a.max_tokens), '--max-new-tokens', str(self.a.max_new_tokens),
                '--attention', self.a.attention, '--out', out]
        if inspection:
            args += ['--allow-incomplete-inspection']
        if adapter:
            args += ['--adapter', adapter]
        self.qcmd(label, 'infer.py', args)
        response = rows(out/'responses.jsonl')
        expected = self.ids[ids]
        require(len(response) == len(expected) and {x['example_id'] for x in response} == set(expected), f'Incomplete {label} outputs')
        require(load(out/'completed.json')['n_examples'] == len(expected), f'Incomplete {label} receipt')
        return out

    def evaluate(self, s, d, ids, label, *, predictions=None, inspection=False):
        out = self.out / (label+'_metrics.json')
        args = ['--dataset', d, '--split', s, '--ids', self.out/(ids+'_ids.json'), '--out', out]
        if predictions:
            args += ['--predictions', predictions/'responses.jsonl']
        else:
            args += ['--mode', 'b0']
        if inspection:
            args += ['--inspection']
        self.qcmd(label+'_score', 'evaluate.py', args)
        return out

    def extra_valid(self, d, label, predictions=None, inspection=False):
        args = ['--dataset',d,'--split','valid','--out',self.out/(label+'_specialist.json')]
        if predictions: args += ['--predictions',predictions/'responses.jsonl']
        if inspection: args += ['--inspection']
        self.qcmd(label+'_specialist','evaluate_specialist.py',args)
        args = ['--dataset',d,'--split','valid','--out',self.out/(label+'_recording_logs.json')]
        if predictions: args += ['--predictions',predictions/'responses.jsonl']
        else: args += ['--mode','b0']
        if inspection: args += ['--inspection']
        self.qcmd(label+'_aggregate','aggregate_recording.py',args)

    def prepare_reviewed(self):
        # This code never creates a review decision. It consumes actual decisions supplied by user.
        result = {}
        for s, decisions in [('train', self.a.train_decisions), ('valid', self.a.valid_decisions)]:
            es, rs = dataset(self.drafts[s], s)
            ds = table(decisions, 'example_id')
            require(set(ds) == set(es), f'{s}: every slot needs a supplied review/acceptance decision for full run')
            for k, e in es.items():
                v = rs[e['record_id']]['visual']; d = ds[k]
                require(d.get('decision') in ('accept_annotation','human_verified'), f'{s}/{k}: unresolved/excluded slot; full 500/74 allocation must be resolved explicitly')
                if e['family'] == 'D' or e['supervision']['status'] == 'review_required':
                    require(d['decision'] == 'human_verified', f'{s}/{k}: human verification required')
                if v['kind'] == 'image' and not rs[e['record_id']]['evidence']['spatial'].get('source',{}).get('input_image_sha256'):
                    require(d.get('media_identity_confirmed') is True, f'{s}/{k}: legacy JPEG identity unconfirmed')
            source = self.drafts[s]
            if s == 'valid':
                source = self.out / 'valid_approved_plan'
                shutil.copytree(self.drafts[s], source)
                plan = load(source/'plan.json'); original = self.q/'validation_plan_74.json'
                old = {x['slot_id']:x for x in load(original)['slots']}; new = {x['slot_id']:x for x in plan['slots']}
                changed = {k for k in old if old[k] != new[k]}
                require(changed == {'A05','A08'} and new['A05']['video_id']=='P05_05_01' and new['A08']['video_id']=='P09_02_01', 'Unexpected validation repairs')
                require(all(old[k]['protocol_id']==new[k]['protocol_id'] and old[k]['family']==new[k]['family']=='A' for k in changed), 'Repair changes protocol/family')
                plan['status'] = 'approved_image_slot_repair'
                plan['approval'] = {'approved_by': self.a.approve_image_repairs, 'note': 'Explicit operator approval of existing same-protocol A05/A08 inspection substitutions; no model-based selection.',
                                    'slots_sha256': canonical_hash(plan['slots']), 'original_plan_sha256': sha(original)}
                dump(source/'plan.json',plan)
                # Original bundle checksum manifest no longer describes this explicit plan revision.
                (source/'SHA256SUMS.json').unlink(missing_ok=True)
            reviewed = self.out / (s+'_reviewed')
            self.qcmd(s+'_apply_review','release_dataset.py',['apply','--dataset',source,'--decisions',decisions,'--out',reviewed])
            result[s] = reviewed
        return result

    def release(self, reviewed):
        result = {}
        for s,d in reviewed.items():
            probe = self.out/(s+'_processor_audit.json')
            # Actual pinned processor on the same GPU VM; required by existing release contract.
            self.qcmd(s+'_processor_audit','probe_processor.py',[*self.common(s,d),'--split',s,'--max-tokens',str(self.a.max_tokens),'--examples',*self.ids[s],'--out',probe])
            out = self.out/(s+'_released')
            self.qcmd(s+'_release','release_dataset.py',['release','--dataset',d,'--processor-report',probe,'--ids',self.out/(s+'_ids.json'),
                                                          '--revision',self.a.revision,'--vocab',self.vocab,'--max-tokens',str(self.a.max_tokens),
                                                          '--max-new-tokens',str(self.a.max_new_tokens),'--out',out])
            require(set(load(out/'release_manifest.json')['released_ids']) == set(self.ids[s]), f'{s}: incomplete release')
            result[s] = out
        return result

    def monitored_m1(self, train, valid, baseline_metric=None, *, warm_start=None, resume=None):
        m1=self.train('M1',train,'train',valid=valid,warm_start=warm_start,resume=resume)
        state=load(m1/'monitor_state.json');done=load(m1/'completed.json')
        require(state['history'] and done['updates']==state['history'][-1]['step'],'Monitoring/training completion mismatch')
        best=state['best'];ckpt=Path(best['checkpoint']);require((ckpt/'adapter/adapter_model.safetensors').is_file(),'Best checkpoint missing')
        # Validate persisted selection against the primary metric report. Prior exact-resume history may refer to the prior run root.
        metric=ckpt.parent/f'validation-{best["step"]:05d}'/'metrics.json'
        semantic=metric.parent/'semantic_metrics.json'
        require(metric.is_file() and semantic.is_file() and composite_score(load(semantic))==best['score'],'Best checkpoint composite mismatch')
        pred=metric.parent;self.extra_valid(valid,'M1_best',predictions=pred,inspection=self.a.mode=='exploratory')
        if baseline_metric:
            self.qcmd('M1_best_vs_B2','compare_paired.py',['--a',baseline_metric,'--b',metric,'--out',self.out/'M1_best_vs_B2.json'])
        selection={'metric':state['metric'],'best':best,'last':state['history'][-1],'early_stopped':done['early_stopped'],
                   'epochs_completed':len(state['history']),'optimizer_updates':done['updates'],'planned_updates':done['planned_updates'],
                   'history':state['history'],'best_metrics':str(metric),'best_semantic_metrics':str(semantic),'best_adapter_sha256':sha(ckpt/'adapter/adapter_model.safetensors'),
                   'caution':'Selected on the small development validation set; not test performance or proof of broad improvement.'}
        dump(self.out/'training_selection.json',selection)
        self.status['result']=('exploratory_' if self.a.mode=='exploratory' else '')+('M1_early_stopped' if done['early_stopped'] else 'M1_epoch_budget_complete');self.status['training_selection']=selection;self.persist_status()

    def reuse_pilot(self, valid):
        """Rescore completed pilot predictions, never change original results.
        Fail closed on input/config/media mismatches. A separate fresh baseline is then required.
        """
        old=self.a.pilot_run
        st=load(old/'workflow_status.json')
        require(st['mode']=='pilot' and st.get('result')=='inspection_baselines_complete_not_primary_evaluation','Pilot not complete')
        require(st['code_commit']==COMMIT and st['model_revision']==self.a.revision,'Pilot backbone or source revision differs')
        cfg=load(old/'train_config.json')
        require(cfg['max_tokens']==self.a.max_tokens and cfg['attention']==self.a.attention and cfg.get('optimizer')=='adamw_8bit_nonpaged','Pilot configuration differs')
        p0=load(old/'P0/completed.json')
        require(p0['stage']=='P0' and p0['nonzero_lr_update_changed_weights'] and p0['updates']==len(self.ids['p0']) and (old/'P0/reload_probe.json').is_file(),'P0 not completed')
        require(load(old/'p0_ids.json')==self.ids['p0'] and st['dataset_hashes']['train']==self.status['dataset_hashes']['train'],'P0 dataset/IDs differ')
        original=old/'inspection/valid74'; orig_es,orig_rs=dataset(original,'valid'); es,rs=dataset(valid,'valid')
        original_hashes={n:sha(original/n) for n in CORE}
        require(original_hashes==st['dataset_hashes']['valid'],'Original pilot data hash mismatch')
        require(set(orig_es)==set(es)==set(self.ids['valid']),'Validation IDs differ')
        # Only target, supervision and eligibility may change at release. All
        # other fields (including question and requested output components) must match.
        def inp(e):return {k:v for k,v in e.items() if k not in ('target','supervision','eligibility')}
        require(all(inp(orig_es[k])==inp(es[k]) and orig_rs[orig_es[k]['record_id']]==rs[es[k]['record_id']] for k in es),'Released validation inputs differ from pilot')
        require(sha(original/'source_manifest.json')==sha(valid/'source_manifest.json'),'Source manifest differs')
        receipt=load(valid/'release_manifest.json'); metrics={}; provenance={}
        # Validate BOTH passes before scoring. Copy raw responses, preserve provenance.
        for label in ('B1','B2'):
            p=old/label;m=load(p/'manifest.json');rr=rows(p/'responses.jsonl')
            require(m['condition']==label and m['split']=='valid' and m['revision']==self.a.revision and m['max_tokens']==self.a.max_tokens and m['max_new_tokens']==self.a.max_new_tokens and m['seed']==42 and m['audit']['attention']==self.a.attention and m['adapter_sha256'] is None,'Baseline generation contract differs')
            require(m['dataset_hashes']==original_hashes and m['ids']==self.ids['valid'],'Baseline manifest input mismatch')
            require(load(p/'completed.json')['n_examples']==len(es) and len(rr)==len(es) and {x['example_id'] for x in rr}==set(es),'Baseline incomplete')
            require(all(x['processor']['media']['source_sha256']==receipt['source_media_sha256_by_example'][x['example_id']] for x in rr),'Baseline media changed')
            # Same pinned source and inference generator as original pilot; the new
            # cache only wraps decoding. Keep the original manifest, not a fake release receipt.
            out=self.out/label;out.mkdir()
            for n in ('responses.jsonl','manifest.json','completed.json'):shutil.copyfile(p/n,out/n)
            provenance[label]={'pilot_manifest_sha256':sha(p/'manifest.json'),'responses_sha256':sha(p/'responses.jsonl'),'reference_scope':'rescored against released validation; original generation inspection'}
        dump(self.out/'baseline_reuse.json',{'source_run':str(old),'P0_receipt_sha256':sha(old/'P0/completed.json'),'conditions':provenance,'released_validation_hashes':receipt['dataset_hashes']})
        self.status['reused_pilot']=str(old);self.status['completed'].append('pilot_reuse_verified');self.persist_status()
        for label in ('B0','B1','B2'):
            pred=None if label=='B0' else self.out/label
            metrics[label]=self.evaluate('valid',valid,'valid',label,predictions=pred)
            self.extra_valid(valid,label,predictions=pred)
        self.qcmd('B1_vs_B2','compare_paired.py',['--a',metrics['B1'],'--b',metrics['B2'],'--out',self.out/'B1_vs_B2.json'])
        return metrics

    def fit_released(self, train, valid, metrics):
        for label in ('B1','B2'):
            self.qcmd(label+'_semantic','labcv_semantic_eval.py',['--dataset',valid,'--predictions',self.out/label/'responses.jsonl','--strict',metrics[label],'--vocab',self.vocab,'--out',self.out/(label+'_semantic_metrics.json')])
        t0 = self.train('T0',train,'t0')
        t0_ckpts = sorted(t0.glob('checkpoint-*'))
        require(t0_ckpts, 'T0 checkpoint missing')
        t0_pred = self.infer('T0','train',train,'t0','T0_generation',adapter=t0_ckpts[-1])
        t0_metrics = self.evaluate('train',train,'t0','T0',predictions=t0_pred)
        self.qcmd('T0_semantic','labcv_semantic_eval.py',['--dataset',train,'--predictions',t0_pred/'responses.jsonl','--strict',t0_metrics,'--vocab',self.vocab,'--out',self.out/'T0_semantic_metrics.json'])
        tm = load(t0_metrics)
        if tm['valid']==0:print('WARNING: T0 strict schema validity is zero; continuing M1 for semantic learning',flush=True)
        if self.a.stop_after_t0:
            self.status['result'] = 'T0_complete_M1_not_started'; self.persist_status(); return
        self.monitored_m1(train,valid,metrics['B2'])

    def exploratory_fit(self):
        old=self.a.pilot_run; st=load(old/'workflow_status.json');cfg_old=load(old/'train_config.json')
        require(st['result']=='inspection_baselines_complete_not_primary_evaluation' and st['code_commit']==COMMIT and st['model_revision']==self.a.revision,'Completed matching pilot required')
        require(st['dataset_hashes']==self.status['dataset_hashes'] and cfg_old['max_tokens']==self.a.max_tokens and cfg_old['attention']==self.a.attention and cfg_old.get('optimizer')=='adamw_8bit_nonpaged','Pilot data/config mismatch')
        p0=load(old/'P0/completed.json');require(p0['stage']=='P0' and p0['nonzero_lr_update_changed_weights'] and (old/'P0/reload_probe.json').is_file(),'Successful P0 required')
        es,_=dataset(self.drafts['train'],'train');ids=[k for k in self.ids['train'] if es[k]['family']!='D' and es[k]['supervision']['status']=='annotation_grounded_not_visually_reviewed']
        counts=dict(Counter(es[k]['family'] for k in ids));require(counts=={'A':50,'B':75,'C':75,'E':150,'F':75},'Unexpected annotation-grounded allocation')
        excluded=sorted(set(es)-set(ids));self.ids['train']=ids
        rng=random.Random(42);self.ids['t0']=[k for g in 'ABCEF' for k in rng.sample([k for k in ids if es[k]['family']==g],8)]
        for k in ('train','t0'):dump(self.out/(k+'_ids.json'),self.ids[k])
        cfg=load(self.config);cfg['exploratory_annotation_only']=True;cfg['stages']['M1']={'examples':len(ids),'epochs':self.a.epochs,'family_counts':counts};dump(self.config,cfg)
        dump(self.out/'exploratory_policy.json',{'scope':'unreleased_annotation_grounded_training_not_primary_evaluation','train_counts':counts,'excluded_training_ids':excluded,'validation_ids':self.ids['valid'],'validation_caution':'Unreviewed references and proposed image substitutions; D has no adjudicated reference. No test split.','pilot_run':str(old),'pilot_status_sha256':sha(old/'workflow_status.json'),'T0_examples':len(self.ids['t0']),'reason':'Explicit operator selection of exploratory training; no review approvals generated.'})
        self.status['exploratory_annotation_only']=True;self.status['family_counts']={'train':counts,'valid':COUNTS['valid']};self.status['reused_pilot']=str(old);self.persist_status()
        for label in ('B1','B2'):
            m=load(old/label/'manifest.json');rr=rows(old/label/'responses.jsonl');require(m['condition']==label and m['revision']==self.a.revision and m['dataset_hashes']==st['dataset_hashes']['valid'] and m['max_tokens']==self.a.max_tokens and m['max_new_tokens']==self.a.max_new_tokens and len(rr)==len(self.ids['valid']) and {x['example_id'] for x in rr}==set(self.ids['valid']),'Baseline mismatch: '+label)
            shutil.copytree(old/label,self.out/label)
        for n in ('B0_metrics.json','B1_metrics.json','B2_metrics.json','B1_vs_B2.json'):
            shutil.copyfile(old/n,self.out/n)
        # Real processor checks remain in every training/inference microbatch; no full release audit or fake receipt.
        for label in ('B1','B2'):
            self.qcmd(label+'_semantic','labcv_semantic_eval.py',['--dataset',self.drafts['valid'],'--predictions',self.out/label/'responses.jsonl','--strict',self.out/(label+'_metrics.json'),'--vocab',self.vocab,'--out',self.out/(label+'_semantic_metrics.json')])
        t0=self.train('T0',self.drafts['train'],'t0');ckpts=sorted(t0.glob('checkpoint-*'));require(ckpts,'T0 checkpoint missing')
        pred=self.infer('T0','train',self.drafts['train'],'t0','T0_generation',inspection=True,adapter=ckpts[-1])
        metric=self.evaluate('train',self.drafts['train'],'t0','T0',predictions=pred,inspection=True)
        self.qcmd('T0_semantic','labcv_semantic_eval.py',['--dataset',self.drafts['train'],'--predictions',pred/'responses.jsonl','--strict',metric,'--vocab',self.vocab,'--out',self.out/'T0_semantic_metrics.json'])
        if load(metric)['valid']==0:print('WARNING: T0 strict schema validity is zero; continuing M1 for semantic learning',flush=True)
        if self.a.stop_after_t0:
            self.status['result']='exploratory_T0_complete';self.persist_status();return
        self.monitored_m1(self.drafts['train'],self.drafts['valid'],self.out/'B2_metrics.json')

    def workflow(self):
        self.checkout()
        self.setup_env()  # Fail on driver/kernel incompatibility before large media transfer.
        if self.a.mode=='continue':
            released=self.released_data_setup()
            self.monitored_m1(released['train'],released['valid'],warm_start=self.a.warm_start,resume=self.a.resume_checkpoint)
            return
        self.data_setup()
        if self.a.mode=='exploratory':
            self.exploratory_fit();return
        reviewed = self.prepare_reviewed() if self.a.mode in ('full','train') else None
        if self.a.mode=='train':
            released=self.release(reviewed)
            metrics=self.reuse_pilot(released['valid'])
            self.fit_released(released['train'],released['valid'],metrics)
            return
        self.train('P0', reviewed['train'] if reviewed else self.drafts['train'], 'p0', probe=True)
        if self.a.mode == 'smoke':
            self.infer('B2','valid',self.drafts['valid'],'smoke_valid','B2_smoke',inspection=True)
            self.status['result'] = 'P0_and_generation_smoke_complete'; self.persist_status(); return
        released = self.release(reviewed) if reviewed else None
        valid = released['valid'] if released else self.drafts['valid']
        inspection = released is None
        # B2 first checks actual full-context generation and fails immediately on runtime error.
        b2 = self.infer('B2','valid',valid,'valid','B2',inspection=inspection)
        b1 = self.infer('B1','valid',valid,'valid','B1',inspection=inspection)
        metrics = {}
        for label,p in [('B0',None),('B1',b1),('B2',b2)]:
            metrics[label] = self.evaluate('valid',valid,'valid',label,predictions=p,inspection=inspection)
            self.extra_valid(valid,label,predictions=p,inspection=inspection)
        self.qcmd('B1_vs_B2','compare_paired.py',['--a',metrics['B1'],'--b',metrics['B2'],'--out',self.out/'B1_vs_B2.json'])
        if inspection:
            self.status['result'] = 'inspection_baselines_complete_not_primary_evaluation'; self.persist_status(); return
        self.fit_released(released['train'],released['valid'],metrics)

    def backup(self):
        if not self.a.backup:
            return
        remote = self.a.backup.rstrip('/') + '/' + self.out.name
        require(self.rclone or shutil.which('rclone'), 'rclone required for backup')
        # Immutable final upload; mutable epoch statistics were uploaded only as snapshots.
        paths=final_files(self.out,selective=not self.a.no_epoch_backup)
        total=sum(p.stat().st_size for p in paths)
        rolling=0
        status=self.out/'.epoch_transfer/status.json'
        if status.is_file() and load(status).get('latest_resume_step') is not None:
            step=load(status)['latest_resume_step']; p=self.out/'M1'/f'checkpoint-{step:05d}'/STATE
            if p.is_file(): rolling=p.stat().st_size
        require(total+rolling<=20_000_000_000, 'Run output exceeds 20 GB backup budget; archive selectively instead')
        print(f'Backing up {total/1e9:.3f} GB of run artifacts to {remote}', flush=True)
        with tempfile.NamedTemporaryFile(mode='w',dir=self.root,encoding='utf-8') as f:
            f.write('\n'.join(p.relative_to(self.out).as_posix() for p in paths)+'\n'); f.flush()
            subprocess.run([self.rclone or shutil.which('rclone'), 'copy', str(self.out), remote,
                            '--files-from-raw', f.name,'--immutable','--checksum','--stats','30s'],check=True,env=self.env)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--mode', choices=['smoke','pilot','full','train','continue','exploratory'], default='pilot', help='pilot: inspection; full: repeat all; train: reuse completed pilot, release+T0+M1; continue: warm start or resume')
    p.add_argument('--work-root', type=absolute, required=True, help='Persistent absolute VM directory, preferably SSD')
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument('--drive-root', help='Existing rclone remote and lab-cv path, e.g. columbia:lab-cv (use your actual configured name)')
    src.add_argument('--local-lab-root', type=absolute, help='Absolute path to already staged/mounted lab-cv root; no media duplication')
    p.add_argument('--repo', type=absolute, help='Existing clean repo checkout; default WORK/repo')
    p.add_argument('--venv', type=absolute, help='Existing or new isolated env; default WORK/env_qwen_v210_blackwell_cu128')
    p.add_argument('--python', type=absolute, help='Python 3.10/3.11 executable for new venv')
    p.add_argument('--gpu', help='CUDA_VISIBLE_DEVICES selection, e.g. 0 or GPU UUID; default respects existing visibility and uses logical cuda:0')
    p.add_argument('--revision', default=MODEL_REV, help='Exact immutable Qwen model revision; keep same across conditions')
    p.add_argument('--max-tokens', type=int, default=65536)
    p.add_argument('--max-new-tokens', type=int, default=8192)
    p.add_argument('--attention', choices=['sdpa','flash_attention_2'], default='sdpa')
    p.add_argument('--pilot-run',type=absolute,help='Completed local pilot run to verify and reuse in train mode')
    p.add_argument('--cache-gib',type=int,default=40,help='Local exact RGB cache cap in GiB; zero disables; 35 GiB reserved free space')
    p.add_argument('--train-decisions', type=absolute, help='Actual complete train review decisions JSONL, full mode only')
    p.add_argument('--valid-decisions', type=absolute, help='Actual complete validation review decisions JSONL, full mode only')
    p.add_argument('--approve-image-repairs', help='Full mode only: explicitly approve existing validation A05/A08 repairs; provide approver name')
    p.add_argument('--epochs',type=int,default=10,help='Maximum main-training epochs (initial or new warm-start phase)')
    p.add_argument('--patience',type=int,default=5,help='Stop after this many consecutive validation epochs without improvement')
    p.add_argument('--validation-loss',action='store_true',help='Optional extra teacher-forced validation forward passes, not a stopping criterion')
    p.add_argument('--min-delta',type=float,default=0.0,help='Minimum absolute composite-score improvement for patience reset; 0 means any strict improvement')
    p.add_argument('--train-release',type=absolute,help='Continue mode: existing released train dataset (possibly expanded)')
    p.add_argument('--valid-release',type=absolute,help='Continue mode: fixed released validation dataset')
    init=p.add_mutually_exclusive_group()
    init.add_argument('--warm-start',type=absolute,help='Continue mode: initialize from a prior M1 adapter, fresh optimizer/scheduler')
    init.add_argument('--resume-checkpoint',type=absolute,help='Continue mode: trusted same-manifest checkpoint, including completed monitor state')
    p.add_argument('--stop-after-t0', action='store_true', help='Optional full-mode stop after T0 metrics; no automatic claim of overfit')
    p.add_argument('--backup', help='Optional rclone destination root; uploads each M1 epoch and backs up on exit')
    p.add_argument('--no-epoch-backup',action='store_true',help='Disable incremental uploads; retain full original end-of-run backup')
    a = p.parse_args()
    require(re.fullmatch('[0-9a-f]{40}', a.revision), 'Model revision must be 40 lowercase hex digits')
    require(a.max_tokens > a.max_new_tokens > 0, 'Invalid token budgets')
    require(1<=a.epochs<=10 and a.patience>=1 and math.isfinite(a.min_delta) and 0<=a.min_delta<1,'Invalid epoch/early-stop budget (maximum ten epochs per phase)')
    if a.mode=='continue':
        require(a.train_release and a.train_release.is_dir() and a.valid_release and a.valid_release.is_dir() and (a.warm_start or a.resume_checkpoint),'Continue mode requires released datasets and a warm-start or exact-resume checkpoint')
        require((a.warm_start or a.resume_checkpoint).is_dir(),'Checkpoint directory not found')
    else:
        require(not (a.train_release or a.valid_release or a.warm_start or a.resume_checkpoint),'Continuation flags require --mode continue')
    require(a.cache_gib>=0,'Invalid cache budget')
    require((a.mode in ('train','exploratory'))==bool(a.pilot_run),'--mode train/exploratory requires --pilot-run')
    if a.pilot_run:require(a.pilot_run.is_dir(),'Pilot run not found')
    if a.mode in ('full','train'):
        require(a.train_decisions and a.train_decisions.is_file() and a.valid_decisions and a.valid_decisions.is_file()
                and a.approve_image_repairs and a.approve_image_repairs.strip(), 'Full/train mode requires genuine review decisions and explicit image-repair approval; use pilot for immediate inference')
    else:
        require(not (a.train_decisions or a.valid_decisions or a.approve_image_repairs or (a.stop_after_t0 and a.mode!='exploratory')), 'Review flags require full/train mode')
    runner = Run(a)
    try:
        runner.workflow()
    except BaseException as e:
        runner.status['result'] = 'stopped_on_failure'
        runner.status['error'] = str(e); runner.persist_status()
        print(f'FAILED. Partial artifacts retained at {runner.out}', file=sys.stderr, flush=True)
        raise
    finally:
        if a.backup:
            try:
                runner.backup()
            except Exception as e:
                print(f'Backup failed; local results remain at {runner.out}: {e}', file=sys.stderr)
                runner.status['backup_error'] = str(e); runner.persist_status()
    print(f'Completed. Results: {runner.out}', flush=True)


if __name__ == '__main__':
    main()
