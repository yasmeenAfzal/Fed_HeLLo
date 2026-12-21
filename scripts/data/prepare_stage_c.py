"""Stage C data and model download (CP-10d 0030, docs/STAGE_C.md; CP-10d 0038: use scripts/stage_c/prefetch.py, which reads
the names from the code and configs and verifies offline; this script keeps --check and the manifest). Run ONCE on the login node (internet; downloads
only, no training), in the fedhello env, with the same HF_HOME as the jobs. Compute jobs then run offline
(HF_HUB_OFFLINE=1, HF_DATASETS_OFFLINE=1, TRANSFORMERS_OFFLINE=1).

    python scripts/data/prepare_stage_c.py                # download what is missing, write data/stage_c_manifest.json
    python scripts/data/prepare_stage_c.py --check        # offline: load everything from the cache, print the manifest
    python scripts/data/prepare_stage_c.py --only ledgar dolly15k

What it fetches (the sources of the authors' code, TNI-playground/FedFM @ 8e503fa, Fed-pilot):
  datasets  lex_glue/ledgar (as the original Fed-HeLLo loader), TNILab/DomainNet_FL, TNILab/Natural_Instruction_FL,
            cifar100 (already cached for CP-10), evaluate 'accuracy'
  Dolly-15k the authors' split files data/dataset/dolly15k/{train,test}_data.json (JSON lines), from GitHub at the
            pinned commit, checked against the sha256 below
  models    google/vit-base-patch16-224-in21k (+ image processor), bert-base-uncased (+ tokenizer),
            datajuicer/LLaMA-1B-dj-refine-150B and facebook/opt-1.3b (+ tokenizers)
The manifest records row counts, class / category / domain counts and the LLM layer counts, which the configs assume
(lora_layer 24; DomainNet-121 <= 1e5 training rows for the authors' domain partitioner)."""
import argparse
import hashlib
import json
import os
import sys
import urllib.request

REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, REPO)
FEDFM = 'https://raw.githubusercontent.com/TNI-playground/FedFM/8e503faf703eba105222322f114c2470b6e8b784'
DOLLY_SHA256 = {'train_data.json': '2a5a53187e935bffbc5162f3407c39551d1f1e5d8e43374e0b45c53a7bfc8611',
                'test_data.json': '0f24da6bfcb38b809d661751974194dbbda52b564ed9791e2b8f0bc2f05cd931'}
MODELS = {'vit': 'google/vit-base-patch16-224-in21k', 'bert': 'bert-base-uncased',
          'llama': 'datajuicer/LLaMA-1B-dj-refine-150B', 'opt': 'facebook/opt-1.3b'}
ITEMS = ('cifar100', 'ledgar', 'domainnet121', 'natural_instruction', 'dolly15k', 'models', 'evaluate')


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''):
            h.update(b)
    return h.hexdigest()


def dolly(check):
    out = {}
    d = os.path.join(REPO, 'data', 'dataset', 'dolly15k')
    os.makedirs(d, exist_ok=True)
    for name, want in DOLLY_SHA256.items():
        p = os.path.join(d, name)
        if not os.path.isfile(p) or sha256(p) != want:
            if check:
                raise SystemExit(f'{p} missing or wrong sha256 (run without --check on the login node)')
            urllib.request.urlretrieve(f'{FEDFM}/Fed-pilot/data/dataset/dolly15k/{name}', p)
        got = sha256(p)
        if got != want:
            raise SystemExit(f'{p}: sha256 {got} != {want}')
        rows = [json.loads(x) for x in open(p) if x.strip()]
        out[name] = {'rows': len(rows), 'sha256': got, 'categories': sorted({r['category'] for r in rows})}
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('--check', action='store_true', help='offline: load from the cache only')
    ap.add_argument('--only', nargs='*', choices=ITEMS, default=list(ITEMS))
    a = ap.parse_args(argv)
    if a.check:
        for k in ('HF_HUB_OFFLINE', 'HF_DATASETS_OFFLINE', 'TRANSFORMERS_OFFLINE'):
            os.environ[k] = '1'
    if not os.environ.get('HF_HOME'):
        raise SystemExit('set HF_HOME to the cache the jobs use')
    from datasets import load_dataset
    man = {'hf_home': os.environ['HF_HOME'], 'check': a.check}
    if 'cifar100' in a.only:
        ds = load_dataset('cifar100')
        man['cifar100'] = {s: len(ds[s]) for s in ds}
    if 'ledgar' in a.only:
        tr, te = load_dataset('lex_glue', 'ledgar', split='train'), load_dataset('lex_glue', 'ledgar', split='test')
        man['ledgar'] = {'train': len(tr), 'test': len(te), 'labels': len(set(tr['label']))}
    if 'domainnet121' in a.only:
        ds = load_dataset('TNILab/DomainNet_FL')
        man['domainnet121'] = {'train': len(ds['train']), 'test': len(ds['test']),
                               'classes': len(ds['train'].features['label'].names),
                               'domains': sorted(set(ds['train']['domain'])),
                               'partitioner_ok': len(ds['train']) <= 1e5}
    if 'natural_instruction' in a.only:
        ds = load_dataset('TNILab/Natural_Instruction_FL')
        man['natural_instruction'] = {'train': len(ds['train']), 'test': len(ds['test']),
                                      'categories': len(set(ds['train']['category'])),
                                      'columns': ds['train'].column_names}
    if 'dolly15k' in a.only:
        man['dolly15k'] = dolly(a.check)
    if 'evaluate' in a.only:
        import evaluate
        evaluate.load('accuracy')
        man['evaluate'] = 'accuracy cached'
    if 'models' in a.only:
        from transformers import (AutoConfig, AutoImageProcessor, AutoModelForCausalLM, AutoModelForImageClassification,
                                  AutoModelForSequenceClassification, AutoTokenizer)
        AutoImageProcessor.from_pretrained(MODELS['vit'])
        AutoModelForImageClassification.from_pretrained(MODELS['vit'])
        AutoTokenizer.from_pretrained(MODELS['bert'], do_lower_case=True, use_fast=True)
        AutoModelForSequenceClassification.from_pretrained(MODELS['bert'], num_labels=100)
        man['models'] = {}
        for k in ('llama', 'opt'):
            AutoTokenizer.from_pretrained(MODELS[k])
            if not a.check:
                AutoModelForCausalLM.from_pretrained(MODELS[k])
            cfg = AutoConfig.from_pretrained(MODELS[k])
            man['models'][MODELS[k]] = {'num_hidden_layers': cfg.num_hidden_layers, 'hidden_size': cfg.hidden_size,
                                        'architectures': cfg.architectures, 'lora_layer_24_ok': cfg.num_hidden_layers == 24}
    out = os.path.join(REPO, 'data', 'stage_c_manifest.json')
    if not a.check:
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out, 'w') as f:
            json.dump(man, f, indent=1)
    print(json.dumps(man, indent=1))
    bad = [k for k, v in man.get('models', {}).items() if not v['lora_layer_24_ok']]
    if bad or (man.get('domainnet121') and not man['domainnet121']['partitioner_ok']):
        print('ATTENTION: a config assumption does not hold (see above); do not start Stage C runs for it', flush=True)
        return 2
    return 0


if __name__ == '__main__':
    sys.exit(main())
