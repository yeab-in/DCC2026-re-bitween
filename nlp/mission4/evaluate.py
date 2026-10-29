"""Generate Mission 4 CSVs and score them using the untouched organizer scorer."""
import argparse
import csv
import json
from pathlib import Path
from data_utils import load_probabilities,sha256
from metrics import score41,score42,halt_indices
from official import score as official_score
from prepare import dump_json
from text_features import CLASSES


def evaluate(checkpoint_dir,data_dir,split):
    out=Path(checkpoint_dir);data_dir=Path(data_dir)
    c,meta=load_probabilities(out/f'probabilities/{split}.npz',out/'model.pt',data_dir/f'{split}.jsonl')
    policy=json.loads((out/'policy.json').read_text())
    if policy['checkpoint_sha256']!=sha256(out/'model.pt'):raise ValueError('Policy/checkpoint mismatch')
    t41,t42=policy['thresholds']['4-1'],policy['thresholds']['4-2']
    halt=halt_indices(c,t42,policy['halt_policy']);dest=out/f'predictions/{split}';dest.mkdir(parents=True,exist_ok=True)
    for mission in ['4-1','4-2']:
        with (dest/f'mission{mission}.csv').open('w',newline='',encoding='utf-8') as f:
            writer=csv.writer(f);writer.writerow(['label_file','step' if mission=='4-1' else 'halt_step','symptom'])
            for i,(name,a,b) in enumerate(zip(c['label_files'],c['offsets'][:-1],c['offsets'][1:])):
                rows=range(a,b) if mission=='4-1' else [halt[i]]
                threshold=t41 if mission=='4-1' else t42
                for row in rows:
                    writer.writerow([name,row-a+1,';'.join(label for label,p in zip(CLASSES,c['probabilities'][row]) if p>=threshold)])
    gold=official_score.load_gold(str(data_dir/f'labels/{split}'),verbose=False)
    if meta['subset']:gold={str(name):gold[str(name)] for name in c['label_files']}
    summary=dict(split=split,calls=len(gold),subset=meta['subset'],source='organizer score.py',actual_wav_cli_verified=False)
    for mission in ['4-1','4-2']:
        report=official_score.score_single(mission,str(dest/f'mission{mission}.csv'),gold);report.pop('_pred')
        if report['warnings']:raise AssertionError(report['warnings'][:5])
        expected=score41(c,t41) if mission=='4-1' else score42(c,t42,policy['halt_policy'])['score']
        if abs(report['score']-expected)>1e-10:raise AssertionError('Official score parity failed')
        dump_json(out/f'reports/{split}_{mission}.json',report)
        summary[mission]={k:v for k,v in report.items() if k!='per_sample'}
    dump_json(out/f'reports/{split}_summary.json',summary);print(summary,flush=True)
    return summary


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint_dir',required=True);p.add_argument('--data_dir',required=True)
    p.add_argument('--split',choices=['dev','validation'],default='validation')
    a=p.parse_args();evaluate(a.checkpoint_dir,a.data_dir,a.split)
