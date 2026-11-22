"""Point-in-time contextual cues from the supplied dispatch transcripts only."""
import gzip,json,re
from pathlib import Path
import numpy as np
CUES={
'frailty':'못\s*(?:서|일어나|걷)|주저앉|힘이\s*(?:빠|없)|축\s*처',
'standing':'일어서|일어나|앉았다|누웠다|일어나다',
'faint':'기절|실신|쓰러|정신을?\s*잃|눈앞|아찔|핑\s*돌|빙빙',
'spinal':'허리|척추|등이\s*아|디스크','balance':'비틀|휘청|균형|중심을?\s*못|걸을\s*수',
'fall':'넘어|낙상|떨어졌|미끄러|부딪|부딫','head_impact':'머리.{0,8}(?:부딪|부딫|박았|다쳤|찧)|뇌진탕',
'cutting':'유리|커터|칼에|칼로|베였|절단|톱에|깨진','bleeding':'피가|피를|피도|출혈|지혈|선혈',
'trauma':'사고|교통|오토바이|자전거|골절|타박|폭행','wound':'상처|찢어|찢긴|벌어져|봉합',
'tearing_area':'손가락|손바닥|손목|발가락|이마|눈썹|턱이',
'diarrhea':'설사|물변|장염|대변|변을|화장실','intake':'음식|먹고|먹었|식사|식중독|체한|급체',
'stomach':'배꼽|아랫배|윗배|명치|복부|복통|맹장|쥐어짜','pregnancy':'임신|임산부|산모|진통|하혈',
'bile':'헛구역|구역질|먹은\s*거|위액|게워|오바이트|토사물|토했',
'chest':'가슴|흉통|심장|협심증|심근','breath':'호흡|숨이|숨을|숨쉬|숨\s*쉬|헐떡|과호흡|산소',
'asthma':'천식|흡입기|기관지|쌕쌕|가래','infection':'감기|독감|코로나|폐렴|몸살|기침|오한|떨려',
'fever_measure':'체온|해열제|열이|고열|도까지|3[789]\s*도|삼십[칠팔구]\s*도|사십\s*도',
'neurologic':'마비|발음|뇌졸중|말이\s*(?:안|어)|경련|발작|뇌출혈',
'head_pain':'편두통|머리.{0,5}(?:깨|지끈|쑤|아프|아파)|두통','sweat':'식은땀|진땀|땀이|창백',
'alcohol':'술을|만취|음주|소주|주취','blood_sugar':'당뇨|저혈당|혈당|인슐린',
'pressure':'혈압|고혈압|저혈압','longterm':'지병|기저질환|평소|원래\s*앓|수술|입원',
'dialysis':'투석|신부전|항암','self_report':'제가|제\s*몸|저한테|저인데','other_report':'저희|우리|제\s*(?:어머니|아버지|아이)|친구가',
'child':'아기|애기|신생아|개월|유아|소아|어린이|유치원|초등','elder':'할머니|할아버지|어르신|노인|요양',
'acute':'갑자기|방금|좀\s*전에|조금\s*전에|아까부터','persistent':'어제부터|며칠|이틀|계속|하루\s*종일|몇\s*시간',
'location_pain':'어디가|어느\s*쪽|오른쪽|왼쪽|한쪽','burn':'화상|데였|뜨거운|화재',
'conscious':'의식|반응이|깨워|눈을\s*(?:안|못)|대답을','vomit_intent':'토할\s*(?:것|거|듯)|속이\s*(?:울렁|메스)|미식거|메슥',
'nothing':'없어요|아니요|아닌데|아뇨|그런\s*건\s*없','yes':'^(?:네|예|맞아요|그래요|그렇죠)[ .,!]*$'}
PAT=[re.compile(s) for s in CUES.values()]
def scan(text):return [bool(rx.search(text)) for rx in PAT]
def prepare(split,base,root):
    with np.load(base/'turn_reliability_1120'/(split+'_meta.npz')) as d:o=d['offsets'];names=d['names']
    path=base/('prefix_'+('validation_named' if split=='validation' else split)+'.jsonl.gz')
    bits=np.zeros((o[-1],(len(PAT)+7)//8),np.uint8);role=np.zeros(o[-1],np.uint8)
    cache={}
    with gzip.open(path,'rt') as f:
        for i,l in enumerate(f):
            rec=json.loads(l);assert rec['label_file']==names[i] and len(rec['utterances'])==o[i+1]-o[i]
            for j,(r,s) in enumerate(rec['utterances'],o[i]):
                if s not in cache:cache[s]=np.packbits(scan(s))
                bits[j]=cache[s];role[j]=r
    np.savez_compressed(root/('context_'+split+'.npz'),bits=bits,role=role,n=np.array(len(PAT)))
