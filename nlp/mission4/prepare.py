"""Read source ZIPs/directories and export aligned, call-disjoint Mission 4 data."""
from __future__ import annotations

import csv
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import zipfile

import numpy as np
from iterstrat.ml_stratifiers import MultilabelStratifiedShuffleSplit
from text_features import CLASSES, PREPROCESS_VERSION, clean_text


def dump_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def iter_source(path):
    path = Path(path)
    if path.is_dir():
        for p in sorted(path.rglob('*.json')):
            yield str(p.relative_to(path)), p.read_bytes()
    else:
        with zipfile.ZipFile(path) as z:
            for n in sorted(z.namelist()):
                if n.lower().endswith('.json') and not n.startswith('__MACOSX/'):
                    yield n, z.read(n)


def digest(value):
    return hashlib.sha256(value.encode('utf-8')).hexdigest()


def load_calls(path, source_split):
    calls, excluded, stats, filenames = [], [], Counter(), set()
    for member, payload in iter_source(path):
        stats['source_calls'] += 1
        name = Path(member).name
        if name in filenames:
            raise ValueError(f'Duplicate basename: {name}')
        filenames.add(name)
        d = json.loads(payload)
        reason = None
        # Region/category are eligibility metadata, never model inputs.
        if 'seoul' not in d.get('audioPath', '').replace('\\', '/').lower().split('/'):
            reason = 'not_seoul'
        elif d.get('disasterLarge') != '구급':
            reason = 'not_ambulance'
        labels = [c for c in CLASSES if c in set(d.get('symptom') or [])]
        if not reason and not labels:
            reason = 'no_target_symptom'
        if not reason and not d.get('utterances'):
            reason = 'no_utterances'
        if reason:
            excluded.append({'source_split': source_split, 'label_file': name, 'reason': reason})
            stats[reason] += 1
            continue
        # Python stable sorting retains source order when both timestamps tie.
        raw = sorted(enumerate(d['utterances']),
                     key=lambda x: (int(x[1].get('startAt', 0)), int(x[1].get('endAt', 0))))
        utterances = []
        for index, (original_index, u) in enumerate(raw):
            start, end = int(u.get('startAt', 0)), int(u.get('endAt', 0))
            if start < 0 or end < start:
                raise ValueError(f'Invalid timestamp: {name}, utterance {original_index}')
            original = str(u.get('text', ''))
            text = clean_text(original)
            stats['text_changed'] += text != original
            stats['empty_text_kept'] += not bool(text)
            utterances.append(dict(index=index, step=index + 1, original_index=original_index,
                utt_id=str(u.get('id', index)), start_ms=start, end_ms=end,
                speaker=int(u.get('speaker', -1)), text=text, text_raw=original))
        stats['utterances'] += len(utterances)
        stats['reordered_calls'] += [x[0] for x in raw] != list(range(len(raw)))
        content = json.dumps([(u['speaker'], u['text']) for u in utterances], ensure_ascii=False)
        calls.append(dict(label_file=name, source_split=source_split, source_member=member,
            source_sha256=hashlib.sha256(payload).hexdigest(),
            record_key=digest(str(d.get('recordId') or name)), content_sha256=digest(content),
            audio_path=d.get('audioPath', ''), wav_file=Path(name).stem + '.wav',
            labels=labels, utterances=utterances, _raw=payload))
    stats['eligible_calls'] = len(calls)
    return calls, excluded, dict(stats)


def assign_splits(train, validation, seed, dev_fraction):
    """Group duplicate records/content transitively before splitting calls."""
    all_calls = train + validation
    parents = list(range(len(all_calls)))
    def find(i):
        while parents[i] != i:
            parents[i] = parents[parents[i]]
            i = parents[i]
        return i
    seen = {}
    for i, c in enumerate(all_calls):
        for key in [('record', c['record_key']), ('content', c['content_sha256']), ('file', c['label_file'])]:
            if key in seen:
                parents[find(i)] = find(seen[key])
            else:
                seen[key] = i
    val_roots = {find(i) for i in range(len(train), len(all_calls))}
    groups = defaultdict(list)
    quarantine = []
    for i, c in enumerate(train):
        if find(i) in val_roots:
            quarantine.append(c)
        else:
            groups[find(i)].append(c)
    groups = sorted(groups.values(), key=lambda g: min(c['label_file'] for c in g))
    if len(groups) < 10:
        raise ValueError('At least 10 independent Training groups are required.')
    y = np.array([[int(any(label in c['labels'] for c in g)) for label in CLASSES] for g in groups])
    split = MultilabelStratifiedShuffleSplit(n_splits=1, test_size=dev_fraction, random_state=seed)
    fit, dev = next(split.split(np.zeros((len(groups), 1)), y))
    dev_ids = set(dev)
    result = dict(train=[], dev=[], validation=validation)
    for i, group in enumerate(groups):
        for c in group:
            c['group_id'] = min(x['record_key'] for x in group)
            result['dev' if i in dev_ids else 'train'].append(c)
    for c in validation:
        c['group_id'] = c['record_key']
    return result, quarantine


def prepare(config, out):
    out = Path(out)
    data_dir = out / 'data'
    if data_dir.exists():
        raise FileExistsError(f'{data_dir} exists. Use a new output_dir for a new split.')
    train, excluded_t, stats_t = load_calls(config['train_source'], 'Training')
    val, excluded_v, stats_v = load_calls(config['validation_source'], 'Validation')
    splits, quarantined = assign_splits(train, val, config['seed'], config['dev_fraction'])
    excluded = excluded_t + excluded_v + [dict(source_split='Training', label_file=c['label_file'],
        reason='overlap_with_official_validation') for c in quarantined]
    data_dir.mkdir(parents=True)
    manifest, report = [], {'preprocess_version': PREPROCESS_VERSION, 'seed': config['seed'],
        'dev_fraction': config['dev_fraction'], 'source_stats': {'Training': stats_t, 'Validation': stats_v},
        'quarantined_training_calls': len(quarantined), 'splits': {},
        'ordering': 'stable (int(startAt), int(endAt)); original order for exact ties',
        'input_features': 'observed text and speaker only; metadata/labels are not features'}
    align_path = data_dir / 'utterance_alignment.csv'
    with align_path.open('w', encoding='utf-8', newline='') as af:
        align = csv.DictWriter(af, fieldnames=['split', 'label_file', 'wav_file', 'index', 'step',
            'original_index', 'utt_id', 'start_ms', 'end_ms', 'speaker'])
        align.writeheader()
        for split_name, calls in splits.items():
            calls.sort(key=lambda c: c['label_file'])
            count = Counter(c for sample in calls for c in sample['labels'])
            report['splits'][split_name] = dict(calls=len(calls), utterances=sum(len(c['utterances']) for c in calls),
                class_counts={c: count[c] for c in CLASSES})
            label_dir = data_dir / 'labels' / split_name
            # Only development/validation raw files are needed by the official scorer.
            if split_name != 'train':
                label_dir.mkdir(parents=True)
            with (data_dir / f'{split_name}.jsonl').open('w', encoding='utf-8') as f:
                for c in calls:
                    raw = c.pop('_raw')
                    f.write(json.dumps(c, ensure_ascii=False) + '\n')
                    if split_name != 'train':
                        (label_dir / c['label_file']).write_bytes(raw)
                    manifest.append({k: c[k] for k in ['label_file', 'source_split', 'source_member',
                        'source_sha256', 'record_key', 'content_sha256', 'group_id', 'wav_file', 'audio_path']} |
                        {'split': split_name})
                    for u in c['utterances']:
                        align.writerow({k: u[k] for k in ['index', 'step', 'original_index', 'utt_id', 'start_ms', 'end_ms', 'speaker']} |
                            dict(split=split_name, label_file=c['label_file'], wav_file=c['wav_file']))
    for name, rows, fields in [('split_manifest.csv', manifest, list(manifest[0])),
                              ('excluded_calls.csv', excluded, ['source_split','label_file','reason'])]:
        with (data_dir / name).open('w', encoding='utf-8', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    for a, b in [('train','dev'), ('train','validation'), ('dev','validation')]:
        for key in ['label_file', 'record_key', 'content_sha256']:
            assert not ({c[key] for c in splits[a]} & {c[key] for c in splits[b]}), (a,b,key)
    report['split_manifest_sha256'] = hashlib.sha256((data_dir/'split_manifest.csv').read_bytes()).hexdigest()
    report['dataset_sha256'] = {split: hashlib.sha256((data_dir/f'{split}.jsonl').read_bytes()).hexdigest()
                               for split in ['train','dev','validation']}
    report['cross_split_overlap_checks'] = 'passed: filenames, record IDs, normalized full-dialogue hashes'
    dump_json(data_dir / 'audit.json', report)
    dump_json(out / 'config.snapshot.json', config)
    print(json.dumps(report['splits'], ensure_ascii=False), flush=True)
    return report


def read_calls(path):
    with Path(path).open(encoding='utf-8') as f:
        return [json.loads(line) for line in f if line.strip()]
