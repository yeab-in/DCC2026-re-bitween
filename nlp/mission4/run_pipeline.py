"""Common one-command training/evaluation. Models share every stage except the backbone."""
import argparse
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
from config import add_training_arguments
from train_transformer import train
from evaluate_transformer import export
from tune_policy import tune
from evaluate import evaluate
from prepare import dump_json


def package(checkpoint_dir):
    out=Path(checkpoint_dir);dest=out/'submission';dest.mkdir(exist_ok=True)
    root=Path(__file__).resolve().parent
    for name in ['inference.py','model_code.py','data_utils.py','policy.py','text_features.py',
                 'prepare.py','requirements.txt','README.md']:
        shutil.copy2(root/name,dest/name)
    shutil.copy2(out/'model.pt',dest/'model.pt');shutil.copy2(out/'policy.json',dest/'policy.json')
    shutil.copytree(out/'tokenizer',dest/'tokenizer',dirs_exist_ok=True)
    shutil.copy2(root/'official/score.py',dest/'score.py')
    training=dest/'training';training.mkdir(exist_ok=True)
    for name in ['train_transformer.py','evaluate_transformer.py','evaluate.py','tune_policy.py','run_pipeline.py',
                 'preprocess.py','config.py','data_utils.py','metrics.py','model_code.py','policy.py','prepare.py',
                 'text_features.py','training_state.py','requirements.txt','README.md','inference.py','mission4_common_seolin.ipynb']:
        shutil.copy2(root/name,training/name)
    shutil.copytree(root/'official',training/'official',dirs_exist_ok=True,ignore=shutil.ignore_patterns('__pycache__'))
    for name in ['history.jsonl','run_config.json','provenance.json','training_summary.json']:
        shutil.copy2(out/name,training/name)
    shutil.copy2(out/'history.jsonl',dest/'training_log.txt')
    print(f'Submission runtime and training logs: {dest}',flush=True)


def main():
    args=add_training_arguments(argparse.ArgumentParser(description=__doc__)).parse_args()
    out=Path(args.output_dir)
    train(args)
    export(args.data_dir,out,'dev',args.device,args.batch_size,args.max_eval_rows)
    tune(out,args.data_dir)
    evaluate(out,args.data_dir,'dev')
    # Validation is opened only after the best epoch and stopping policy are frozen.
    export(args.data_dir,out,'validation',args.device,args.batch_size,args.max_eval_rows)
    evaluate(out,args.data_dir,'validation')
    package(out)
    dump_json(out/'environment.json',dict(python=sys.version,packages={p:importlib.metadata.version(p)
        for p in ['torch','transformers','numpy','scipy','scikit-learn','iterative-stratification']}))
    print('Pipeline complete. For a different model, change model_name and output_dir.',flush=True)


if __name__=='__main__':main()
