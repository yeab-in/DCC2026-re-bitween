"""Prepare the shared Mission 4 data once; all model experiments reuse this split."""
import argparse
from pathlib import Path
from prepare import prepare


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train_source',required=True);p.add_argument('--validation_source',required=True)
    p.add_argument('--output_dir',required=True,help='Writes output_dir/data; distribute that data folder unchanged')
    p.add_argument('--seed',type=int,default=42);p.add_argument('--dev_fraction',type=float,default=.15)
    a=p.parse_args()
    prepare(dict(train_source=str(Path(a.train_source).resolve()),validation_source=str(Path(a.validation_source).resolve()),
                 seed=a.seed,dev_fraction=a.dev_fraction),Path(a.output_dir))
