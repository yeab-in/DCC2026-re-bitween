"""Local, network-free tests: changing only the backbone runs the full common pipeline."""
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import wave
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from data_utils import PrefixDataset,load_split
from metrics import score41,score42,halt_indices
from policy import HaltPolicy,decode
from prepare import prepare,load_calls,assign_splits
from text_features import CLASSES,clean_text
from official import score as official_score


class CommonContractTests(unittest.TestCase):
    def test_keep_negation_numbers_and_blank(self):
        self.assertEqual(clean_text('  안\n아파요.  38.5도 (삐-) '),'안 아파요. 38.5도 (삐-)')
        self.assertEqual(clean_text(' \n'),'')

    def test_prefix_has_no_future(self):
        call=dict(labels=['고열'],utterances=[dict(text='현재',speaker=1),dict(text='미래',speaker=0)])
        data=PrefixDataset([call])
        self.assertIn('현재',data[0]['text']);self.assertNotIn('미래',data[0]['text'])
        self.assertIn('미래',data[1]['text'])

    def test_tied_timestamps_keep_source_order(self):
        with tempfile.TemporaryDirectory() as td:
            d=dict(audioPath='x/Seoul/x.wav',disasterLarge='구급',symptom=['고열'],
                   utterances=[dict(id='c',startAt=3,endAt=4,text='끝',speaker=0),
                               dict(id='a',startAt=1,endAt=2,text=' ',speaker=1),
                               dict(id='b',startAt=1,endAt=2,text='아니요',speaker=1)])
            Path(td,'x.json').write_text(json.dumps(d))
            calls,_,_=load_calls(td,'Training')
            self.assertEqual([u['utt_id'] for u in calls[0]['utterances']],['a','b','c'])
            self.assertEqual(calls[0]['utterances'][0]['text'],'')

    def test_duplicate_groups_and_official_validation_are_separated(self):
        train=[dict(label_file=f'{i}.json',record_key=f'r{i}',content_sha256=f't{i}',labels=[CLASSES[i%9]]) for i in range(100)]
        train[1]['record_key']=train[0]['record_key'];train[2]['content_sha256']=train[1]['content_sha256']
        val=[dict(label_file='v.json',record_key=train[2]['record_key'],content_sha256='v',labels=['고열'])]
        s,q=assign_splits(train,val,42,.15)
        self.assertEqual({c['label_file'] for c in q},{'0.json','1.json','2.json'})
        for k in ['label_file','record_key','content_sha256']:
            self.assertFalse({c[k] for c in s['train']}&{c[k] for c in s['dev']})
            self.assertFalse({c[k] for c in s['train']}&{c[k] for c in s['validation']})

    def test_offline_policies_match_online_and_official_scores(self):
        rng=np.random.default_rng(7);lengths=[2,5,18];offsets=np.r_[0,np.cumsum(lengths)]
        c=dict(probabilities=rng.random((sum(lengths),9)),offsets=offsets,gold=(rng.random((3,9))>.6).astype(int))
        c['gold'][:,0]=1
        gold={str(i):official_score.GoldSample(str(i),[k for k,v in zip(CLASSES,g) if v],n,[],[]) for i,(g,n) in enumerate(zip(c['gold'],lengths))}
        p41={str(i):{t:decode(p,.5) for t,p in enumerate(c['probabilities'][a:b],1)} for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:]))}
        self.assertAlmostEqual(score41(c,.5),official_score.score_mission_4_1(p41,gold)['score'])
        for config in [dict(kind='end'),dict(kind='fixed',step=5),dict(kind='confidence',confidence=.75,min_step=5),dict(kind='stable',confidence=.6,min_step=5,patience=2)]:
            chosen=halt_indices(c,.5,config);p42={}
            for i,(a,b) in enumerate(zip(offsets[:-1],offsets[1:])):
                policy=HaltPolicy(config);last=b-1
                for t,row in enumerate(range(a,b),1):
                    if policy.observe(t,c['probabilities'][row],decode(c['probabilities'][row],.5)):
                        last=row;break
                self.assertEqual(chosen[i],last);p42[str(i)]=(last-a+1,decode(c['probabilities'][last],.5))
            self.assertAlmostEqual(score42(c,.5,config)['score'],official_score.score_mission_4_2(p42,gold)['score'])
        self.assertEqual(official_score.earliness_weight(1,2),.5)

    def test_only_predictor_changes_in_official_template(self):
        def outside(s):
            a=s.index('class Predictor:');b=s.index('# =============================================================================\n# 실행 루프',a)
            return s[:a],s[b:]
        self.assertEqual(outside((ROOT/'inference.py').read_text()),outside((ROOT/'official/inference.py').read_text()))

    def test_changed_shared_data_is_rejected(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td);manifest=root/'split_manifest.csv';manifest.write_text('split,label_file\ntrain,a.json\n')
            data=root/'train.jsonl';data.write_text(json.dumps({'source_split':'Training','label_file':'a.json'})+'\n')
            audit=dict(split_manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                       dataset_sha256={'train':hashlib.sha256(data.read_bytes()).hexdigest()},splits={'train':{'calls':1}})
            (root/'audit.json').write_text(json.dumps(audit))
            self.assertEqual(len(load_split(root,'train')),1)
            data.write_text(data.read_text()+'\n')
            with self.assertRaisesRegex(ValueError,'data changed'):load_split(root,'train')


class ModelSwapIntegrationTests(unittest.TestCase):
    def test_bert_electra_roberta_same_pipeline_and_official_cli(self):
        from tokenizers import Tokenizer,models,pre_tokenizers,processors
        from transformers import PreTrainedTokenizerFast,BertConfig,BertModel,ElectraConfig,ElectraModel,RobertaConfig,RobertaModel
        import torch
        torch.set_num_threads(2)
        with tempfile.TemporaryDirectory(prefix='mission4_common_test_') as td:
            tmp=Path(td);raw_train=tmp/'raw_train';raw_val=tmp/'raw_val';audio=tmp/'audio'
            for folder in [raw_train,raw_val,audio]:folder.mkdir()
            for i in range(54):
                destination=raw_train if i<45 else raw_val
                us=[dict(id=f'{i}-{t}',startAt=t*40,endAt=(t+1)*40,speaker=t%2,
                         text=f'환자 {i} 번 {t} 열이 나요 아니요 숨이 차요') for t in range(3+i%5)]
                d=dict(audioPath=f'x/Seoul/{i}.wav',disasterLarge='구급',recordId=f'record{i}',symptom=[CLASSES[i%9]],utterances=us)
                (destination/f'{i}.json').write_text(json.dumps(d,ensure_ascii=False))
                if i>=45:
                    with wave.open(str(audio/f'{i}.wav'),'wb') as w:
                        w.setnchannels(2);w.setsampwidth(2);w.setframerate(8000)
                        w.writeframes(np.zeros((8000,2),dtype=np.int16).tobytes())
            prepare(dict(train_source=str(raw_train),validation_source=str(raw_val),seed=42,dev_fraction=.2),tmp/'prepared')
            data=tmp/'prepared/data'
            vocab={w:i for i,w in enumerate(['[PAD]','[UNK]','[CLS]','[SEP]','[MASK]','환자','번','열이','나요','아니요','숨이','차요'])}
            tokenizer=Tokenizer(models.WordPiece(vocab=vocab,unk_token='[UNK]'))
            tokenizer.pre_tokenizer=pre_tokenizers.Whitespace()
            tokenizer.post_processor=processors.TemplateProcessing(single='[CLS] $A [SEP]',special_tokens=[('[CLS]',2),('[SEP]',3)])
            fast=PreTrainedTokenizerFast(tokenizer_object=tokenizer,unk_token='[UNK]',pad_token='[PAD]',cls_token='[CLS]',sep_token='[SEP]',mask_token='[MASK]')
            cases=[('bert',BertModel,BertConfig),('electra',ElectraModel,ElectraConfig),('roberta',RobertaModel,RobertaConfig)]
            env=dict(os.environ,HF_HUB_OFFLINE='1',TOKENIZERS_PARALLELISM='false')
            runtime=os.environ.get('MISSION4_TEST_EXTRA_PYTHONPATH')
            if runtime:env['PYTHONPATH']=runtime+os.pathsep+env.get('PYTHONPATH','')
            for name,model_type,config_type in cases:
                with self.subTest(backbone=name):
                    checkpoint=tmp/name;checkpoint.mkdir()
                    config=config_type(vocab_size=len(vocab),hidden_size=16,embedding_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,max_position_embeddings=128,pad_token_id=0)
                    model_type(config).save_pretrained(checkpoint);fast.save_pretrained(checkpoint)
                    out=tmp/f'run_{name}'
                    cmd=[sys.executable,str(ROOT/'run_pipeline.py'),'--data_dir',str(data),'--model_name',str(checkpoint),
                         '--output_dir',str(out),'--device','cpu','--epochs','1','--prefixes_per_call','2',
                         '--batch_size','4','--max_length','24','--stride','4','--local_files_only']
                    p=subprocess.run(cmd,env=env,capture_output=True,text=True)
                    self.assertEqual(p.returncode,0,p.stdout[-3000:]+p.stderr[-6000:])
                    for mission in ['4-1','4-2']:
                        csv_path=tmp/f'{name}_{mission}.csv'
                        cmd=[sys.executable,str(out/'submission/inference.py'),'--mission',mission,'--audio_dir',str(audio),
                             '--label_dir',str(data/'labels/validation'),'--ckpt_path',str(out/'submission/model.pt'),'--output',str(csv_path)]
                        p=subprocess.run(cmd,env=env,capture_output=True,text=True)
                        self.assertEqual(p.returncode,0,p.stdout[-1000:]+p.stderr[-6000:])
                        self.assertEqual(csv_path.read_text(),(out/f'predictions/validation/mission{mission}.csv').read_text())
                    summary=json.loads((out/'reports/validation_summary.json').read_text())
                    self.assertEqual(summary['calls'],9)
                    self.assertEqual(summary['4-1']['warnings'],[])
                    print(f'{name}: train/export/policy/score/packaged offline WAV CLI passed',flush=True)


if __name__=='__main__':unittest.main()
