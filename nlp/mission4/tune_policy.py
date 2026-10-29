"""Select shared thresholds and stopping policy on Training/dev cached probabilities."""
import argparse
from pathlib import Path
import numpy as np
from data_utils import load_probabilities,sha256
from metrics import score41,score42
from prepare import dump_json


def tune(checkpoint_dir,data_dir):
    out=Path(checkpoint_dir)
    cache,meta=load_probabilities(out/'probabilities/dev.npz',out/'model.pt',Path(data_dir)/'dev.jsonl')
    thresholds=[round(float(t),2) for t in np.arange(.15,.81,.05)]
    curve=[dict(threshold=t,score=score41(cache,t)) for t in thresholds]
    policies=[dict(kind='end')]+[dict(kind='fixed',step=k) for k in [5,8,12,16,24,40]]
    for confidence in [.6,.75,.9]:
        policies.append(dict(kind='confidence',confidence=confidence,min_step=5))
        for patience in [2,3]:policies.append(dict(kind='stable',confidence=confidence,min_step=5,patience=patience))
    trials=[score42(cache,t,policy) for t in thresholds for policy in policies]
    best41=max(curve,key=lambda r:r['score']);best42=max(trials,key=lambda r:r['score'])
    recipe=dict(checkpoint_sha256=sha256(out/'model.pt'),selection_source='Training/dev',
        subset=meta['subset'],thresholds={'4-1':best41['threshold'],'4-2':best42['threshold']},
        halt_policy=best42['policy'])
    dump_json(out/'policy.json',recipe)
    dump_json(out/'reports/policy_search.json',dict(best41=best41,best42=best42,mission41=curve,mission42=trials))
    print({'4-1':best41,'4-2':best42},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--checkpoint_dir',required=True);p.add_argument('--data_dir',required=True)
    a=p.parse_args();tune(a.checkpoint_dir,a.data_dir)
