"""Preparation/resume contract checks only: no fitting or weight downloads."""
import contextlib
import copy
import io
import json
from pathlib import Path
import random
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
import run_experiments as runner
from model_code import atomic_torch_save
from training_state import (epoch_batches,accumulation_window,rng_state,restore_rng,
                            validate_resume,save_training_state)


class PreparationTests(unittest.TestCase):
    def test_default_does_not_launch_training(self):
        with patch.object(runner,'read_config',return_value={}), \
             patch.object(runner,'preflight',return_value={'training_started':False}), \
             patch.object(runner,'commands',return_value=[]), \
             patch.object(runner,'execute') as execute,contextlib.redirect_stdout(io.StringIO()):
            self.assertEqual(runner.main([]),0)
            execute.assert_not_called()

    def test_only_requested_model_and_resume_flag(self):
        config=json.loads((ROOT/'configs/seolin_text.json').read_text())
        with tempfile.TemporaryDirectory() as td:
            report=dict(data_dir=td,output_root=td,device='cpu')
            runs=runner.commands(config,report,'kf_deberta')
            self.assertEqual(len(runs),1)
            self.assertIn('kakaobank/kf-deberta-base',runs[0][2])
            self.assertNotIn('--resume',runs[0][2])
            runs[0][1].mkdir();(runs[0][1]/'last_training.pt').touch()
            resumed=runner.commands(config,report,'kf_deberta')
            self.assertIn('--resume',resumed[0][2])
            self.assertEqual(runner.identity(runs[0][2],report|{'dataset_sha256':{},'split_manifest_sha256':'a'}),
                             runner.identity(resumed[0][2],report|{'dataset_sha256':{},'split_manifest_sha256':'a'}))
            with self.assertRaisesRegex(ValueError,'Unknown experiment'):runner.commands(config,report,'typo')

    def test_resume_keeps_shuffle_without_consuming_rng(self):
        before=torch.get_rng_state().clone()
        full=epoch_batches(23,4,42,2)
        self.assertEqual(epoch_batches(23,4,42,2,3),full[3:])
        self.assertEqual(sorted(sum(full,[])),list(range(23)))
        self.assertNotEqual(full,epoch_batches(23,4,42,3))
        self.assertTrue(torch.equal(before,torch.get_rng_state()))

    def test_partial_accumulation_window(self):
        self.assertEqual([accumulation_window(i,10,4) for i in range(1,11)],
                         [(4,False)]*3+[(4,True)]+[(4,False)]*3+[(4,True),(2,False),(2,True)])

    def test_rng_roundtrip_is_weights_only_safe(self):
        original=rng_state()
        try:
            state=rng_state()
            expected=(random.random(),np.random.rand(),torch.rand(3))
            with tempfile.TemporaryDirectory() as td:
                p=Path(td)/'rng.pt';atomic_torch_save(state,p)
                restore_rng(torch.load(p,weights_only=True,map_location='cpu'))
            self.assertEqual(random.random(),expected[0]);self.assertEqual(np.random.rand(),expected[1])
            torch.testing.assert_close(torch.rand(3),expected[2])
        finally:restore_rng(original)

    def test_atomic_checkpoint_failure_preserves_last_good_save(self):
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'state.pt';atomic_torch_save({'step':10},p)
            with patch('torch.save',side_effect=OSError('disk full')):
                with self.assertRaises(OSError):atomic_torch_save({'step':20},p)
            self.assertEqual(torch.load(p,weights_only=True),{'step':10})

    def test_checkpoint_contains_restart_state_without_training(self):
        fake=SimpleNamespace(backbone=SimpleNamespace(config=SimpleNamespace(to_json_string=lambda **k:'{"model_type":"bert"}')),
                             state_dict=lambda:{'weight':torch.ones(2)})
        args=SimpleNamespace(max_length=64,stride=16,pooling='max')
        optimizer=SimpleNamespace(state_dict=lambda:{'state':{0:{'step':torch.tensor(7.)}},'param_groups':[]})
        scheduler=SimpleNamespace(state_dict=lambda:{'last_epoch':7})
        with tempfile.TemporaryDirectory() as td:
            p=Path(td)/'last_training.pt'
            save_training_state(p,fake,args,{},optimizer,scheduler,{'seed':42},{'epoch':2,'next_batch':8})
            saved=torch.load(p,map_location='cpu',weights_only=True)
            self.assertEqual(saved['training_state']['progress']['next_batch'],8)
            self.assertEqual(saved['training_state']['scheduler']['last_epoch'],7)
            self.assertIn('rng',saved['training_state'])

    def test_resume_rejects_changed_data_or_settings(self):
        signature={'settings':{'model_name':'a'},'data':{'train_sha256':'original'}}
        validate_resume(signature,copy.deepcopy(signature))
        changed=copy.deepcopy(signature);changed['data']['train_sha256']='modified'
        with self.assertRaisesRegex(ValueError,'changed'):validate_resume(signature,changed)


if __name__=='__main__':unittest.main()
