"""Prepare by default. Model training requires the explicit --start flag."""
from __future__ import annotations
import argparse
from contextlib import contextmanager
from datetime import datetime,timezone
import hashlib
import importlib
import json
import os
from pathlib import Path
import re
import shlex
import shutil
import signal
import subprocess
import sys

ROOT=Path(__file__).resolve().parent
REPO=ROOT.parents[1]


def digest(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def write_json(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
    os.replace(temporary,path)


def resolve(path):
    path=Path(path).expanduser()
    return path.resolve() if path.is_absolute() else (REPO/path).resolve()


def read_config(config_path,local_path):
    config=json.loads(Path(config_path).read_text())
    if local_path and Path(local_path).exists():
        local=json.loads(Path(local_path).read_text())
        unknown=set(local)-{'data_dir','output_root','device','pythonpath'}
        if unknown:raise ValueError(f'Unknown local settings: {unknown}')
        config.update(local)
    names=[e['name'] for e in config['experiments']]
    if len(names)!=len(set(names)) or any(not re.fullmatch(r'[a-z0-9_]+',n) for n in names):
        raise ValueError('Experiment names must be unique simple directory names.')
    for path in reversed(config.get('pythonpath',[])):sys.path.insert(0,str(resolve(path)))
    return config


def preflight(config):
    """Imports, hashes and file checks only; no model construction, download or training."""
    for module in ['numpy','scipy','sklearn','iterstrat','torch','transformers','soundfile']:
        importlib.import_module(module)
    import torch
    device=config.get('device','auto')
    if device=='auto':device='cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu'
    if device=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA is unavailable.')
    if device=='mps' and not torch.backends.mps.is_available():raise RuntimeError('MPS is unavailable.')
    if device not in {'cpu','cuda','mps'}:raise ValueError('Unknown device')
    data=resolve(config['data_dir']);audit=json.loads((data/'audit.json').read_text())
    if digest(data/'split_manifest.csv')!=audit['split_manifest_sha256']:raise ValueError('Split manifest hash mismatch')
    for split in ['train','dev','validation']:
        if digest(data/f'{split}.jsonl')!=audit['dataset_sha256'][split]:raise ValueError(f'{split} data hash mismatch')
    for split in ['dev','validation']:
        if len(list((data/'labels'/split).glob('*.json')))!=audit['splits'][split]['calls']:
            raise ValueError(f'{split} official label count mismatch')
    output=resolve(config['output_root']);ancestor=output
    while not ancestor.exists():ancestor=ancestor.parent
    free=shutil.disk_usage(ancestor).free/1024**3
    if free<20:raise RuntimeError(f'Only {free:.1f} GiB free; need 20 GiB for weights, restart states and packaging.')
    return dict(training_started=False,device=device,data_dir=str(data),output_root=str(output),
                free_disk_gib=round(free,1),splits={k:v['calls'] for k,v in audit['splits'].items()},
                dataset_sha256=audit['dataset_sha256'],split_manifest_sha256=audit['split_manifest_sha256'])


def commands(config,report,only=None):
    # Parse using the same CLI as training, catching typos without importing the trainer.
    from config import add_training_arguments
    parser=add_training_arguments(argparse.ArgumentParser())
    selected=[e for e in config['experiments'] if only is None or e['name']==only]
    if not selected:raise ValueError(f'Unknown experiment: {only}')
    result=[]
    for experiment in selected:
        options={**config['defaults'],**{k:v for k,v in experiment.items() if k!='name'},
                 'data_dir':report['data_dir'],'output_dir':str(Path(report['output_root'])/experiment['name']),
                 'device':report['device']}
        args=[]
        for key,value in options.items():
            if isinstance(value,bool):
                if value:args.append('--'+key)
            elif value is not None:args.extend(['--'+key,str(value)])
        parser.parse_args(args)
        output=Path(options['output_dir'])
        if (output/'last_training.pt').exists():args.append('--resume')
        result.append((experiment['name'],output,[sys.executable,'-u',str(ROOT/'run_pipeline.py'),*args]))
    return result


def identity(command,report):
    return {'command':[a for a in command if a!='--resume'],
            'dataset_sha256':report['dataset_sha256'],'split_manifest_sha256':report['split_manifest_sha256']}


@contextmanager
def single_runner(output_root):
    import fcntl
    output_root.mkdir(parents=True,exist_ok=True)
    with (output_root/'.runner.lock').open('a') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('Another experiment runner is already active.')
        try:yield
        finally:fcntl.flock(lock,fcntl.LOCK_UN)


def execute(config,report,runs):
    env=dict(os.environ,PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false')
    paths=[str(resolve(p)) for p in config.get('pythonpath',[])]
    if paths:env['PYTHONPATH']=os.pathsep.join(paths+[env.get('PYTHONPATH','')])
    def interrupted(signum,frame):raise KeyboardInterrupt
    previous=signal.signal(signal.SIGTERM,interrupted)
    try:
        with single_runner(Path(report['output_root'])):
            for name,output,command in runs:
                expected=identity(command,report);complete=output/'experiment_complete.json'
                if complete.exists():
                    saved=json.loads(complete.read_text())
                    if saved['identity']!=expected or saved['model_sha256']!=digest(output/'model.pt'):
                        raise ValueError(f'{name}: completed run differs; use a new output_root.')
                    print(f'{name}: already complete; skipped.',flush=True);continue
                if (output/'run_config.json').exists() and not (output/'last_training.pt').exists():
                    raise RuntimeError(f'{name}: existing run has no restart state; choose a new output_root.')
                output.mkdir(parents=True,exist_ok=True)
                write_json(output/'launch.json',{'identity':expected,'preflight':report,
                           'started_at_utc':datetime.now(timezone.utc).isoformat()})
                snapshot=output/'source_snapshot';snapshot.mkdir(exist_ok=True)
                if not (output/'last_training.pt').exists():
                    for file in ROOT.glob('*.py'):shutil.copy2(file,snapshot/file.name)
                    write_json(snapshot/'source_sha256.json',{f.name:digest(f) for f in ROOT.glob('*.py')})
                else:
                    hashes=json.loads((snapshot/'source_sha256.json').read_text())
                    if any(digest(ROOT/n)!=h for n,h in hashes.items()):
                        raise ValueError('Source changed since launch; review changes before resuming.')
                print(f'Starting {name}: {shlex.join(command)}',flush=True)
                with (output/'console.log').open('a',encoding='utf-8',buffering=1) as log:
                    log.write('\nSTART '+datetime.now(timezone.utc).isoformat()+'\n')
                    process=subprocess.Popen(command,cwd=REPO,env=env,stdout=subprocess.PIPE,
                                             stderr=subprocess.STDOUT,text=True,bufsize=1)
                    try:
                        for line in process.stdout:print(line,end='',flush=True);log.write(line)
                        status=process.wait()
                    except BaseException:
                        if process.poll() is None:
                            process.send_signal(signal.SIGINT)
                            try:process.wait(timeout=10)
                            except subprocess.TimeoutExpired:process.terminate();process.wait(timeout=10)
                        raise
                    finally:process.stdout.close()
                if status:raise RuntimeError(f'{name} exited with {status}; see {output}/console.log')
                write_json(complete,{'identity':expected,'model_sha256':digest(output/'model.pt'),
                                     'completed_at_utc':datetime.now(timezone.utc).isoformat()})
    finally:signal.signal(signal.SIGTERM,previous)


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',default=str(ROOT/'configs/seolin_text.json'))
    parser.add_argument('--local_config',default=str(ROOT/'config.local.json'))
    parser.add_argument('--only',help='Run/check just one experiment name')
    parser.add_argument('--report',help='Save the preparation-only report to this JSON path')
    parser.add_argument('--start',action='store_true',help='Explicitly start/resume fitting; otherwise check only')
    args=parser.parse_args(argv)
    config=read_config(args.config,args.local_config)
    report=preflight(config);runs=commands(config,report,args.only)
    report['experiments']=[{'name':name,'command':command} for name,_,command in runs]
    print(json.dumps(report,ensure_ascii=False,indent=2))
    if args.report:write_json(args.report,report)
    if not args.start:
        print('READY CHECK ONLY: no model downloaded, no training started. Use --start when authorized.')
        return 0
    execute(config,report,runs)
    return 0


if __name__=='__main__':raise SystemExit(main())
