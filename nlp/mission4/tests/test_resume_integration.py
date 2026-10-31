"""Small offline fitting test: interrupted/resumed training equals uninterrupted fitting."""
import argparse
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from config import add_training_arguments
from prepare import prepare
from text_features import CLASSES
import train_transformer as trainer


class ResumeIntegrationTests(unittest.TestCase):
    def test_interrupted_fit_matches_uninterrupted_weights_and_scores(self):
        from tokenizers import Tokenizer,models,pre_tokenizers,processors
        from transformers import BertConfig,BertModel,PreTrainedTokenizerFast
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix='mission4_resume_') as directory:
            root=Path(directory);train=root/'train';validation=root/'validation'
            train.mkdir();validation.mkdir()
            for i in range(54):
                value=dict(audioPath=f'x/Seoul/{i}.wav',disasterLarge='구급',recordId=f'r{i}',
                    symptom=[CLASSES[i%9]],utterances=[dict(id=f'{i}-{t}',startAt=100*t,endAt=100*(t+1),
                    speaker=t%2,text=f'{i} 환자 머리가 아파요 {t}') for t in range(3)])
                ((train if i<45 else validation)/f'{i}.json').write_text(json.dumps(value))
            prepare(dict(train_source=str(train),validation_source=str(validation),seed=42,dev_fraction=.2),root/'prepared')
            vocabulary={word:i for i,word in enumerate(['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','환자','머리가','아파요'])}
            tokens=Tokenizer(models.WordPiece(vocab=vocabulary,unk_token='[UNK]'))
            tokens.pre_tokenizer=pre_tokenizers.Whitespace()
            tokens.post_processor=processors.TemplateProcessing(single='[CLS] $A [SEP]',special_tokens=[('[CLS]',2),('[SEP]',3)])
            tokenizer=PreTrainedTokenizerFast(tokenizer_object=tokens,unk_token='[UNK]',pad_token='[PAD]',cls_token='[CLS]',sep_token='[SEP]',mask_token='[MASK]')
            source=root/'tiny_bert';source.mkdir()
            BertModel(BertConfig(vocab_size=len(vocabulary),hidden_size=16,num_hidden_layers=1,
                num_attention_heads=2,intermediate_size=24,max_position_embeddings=64,
                hidden_dropout_prob=.2,attention_probs_dropout_prob=.2)).save_pretrained(source)
            tokenizer.save_pretrained(source)
            common=['--data_dir',str(root/'prepared/data'),'--model_name',str(source),'--device','cpu',
                '--epochs','2','--prefixes_per_call','2','--batch_size','2','--gradient_accumulation_steps','3',
                '--max_length','24','--stride','4','--local_files_only','--gradient_checkpointing','--save_every_steps','1']
            def args(output,resume=False):
                return add_training_arguments(argparse.ArgumentParser()).parse_args(common+['--output_dir',str(output)]+(['--resume'] if resume else []))
            baseline=root/'baseline'
            with contextlib.redirect_stdout(io.StringIO()):trainer.train(args(baseline))
            real_save=trainer.save_training_state
            for stop_batch in [6,36]:
                output=root/f'interrupted_{stop_batch}'
                def interrupt(*a,**kw):
                    real_save(*a,**kw)
                    progress=a[-1]
                    if progress['epoch']==1 and progress['next_batch']==stop_batch:
                        raise RuntimeError('simulated power loss after committed checkpoint')
                with self.subTest(stop_batch=stop_batch),contextlib.redirect_stdout(io.StringIO()):
                    with patch.object(trainer,'save_training_state',side_effect=interrupt):
                        with self.assertRaisesRegex(RuntimeError,'simulated power loss'):trainer.train(args(output))
                    trainer.train(args(output,True))
                    for name in ['model.pt','last_training.pt']:
                        expected=torch.load(baseline/name,weights_only=True,map_location='cpu')
                        actual=torch.load(output/name,weights_only=True,map_location='cpu')
                        for key,value in expected['state_dict'].items():
                            torch.testing.assert_close(actual['state_dict'][key],value,rtol=0,atol=0)
                    expected=json.loads((baseline/'training_summary.json').read_text())
                    actual=json.loads((output/'training_summary.json').read_text())
                    self.assertEqual(expected['best_epoch'],actual['best_epoch'])
                    for e,a in zip(expected['history'],actual['history']):
                        self.assertEqual(e['train_loss'],a['train_loss'])
                        self.assertEqual(e['dev_mission41_fixed05'],a['dev_mission41_fixed05'])


if __name__=='__main__':unittest.main()
