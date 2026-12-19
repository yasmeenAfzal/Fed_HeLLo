"""Offline fixtures for the Stage C tests (CP-10d 0030). No mocks: real (tiny) transformers models and tokenizers saved
under the real hub ids in a private HF_HOME, and real datasets (datasets.save_to_disk) under STAGE_C_LOCAL, so
main.py, the loaders, peft, the engines, the FIM and the metrics all run their real code paths on CPU in seconds.

    build(root) -> env dict (HF_HOME, HF_HUB_OFFLINE, STAGE_C_LOCAL, ...) for subprocess runs of main.py
"""
import os

import numpy as np

SNAP = '0' * 40
WORDS = ('the a of to and in is it for on with as was at by an be this that from or are not have one all which '
         'their has more when there can about new also two into time only other some what first most such who over '
         'years after could made many before year then them these so him world may most where city river music '
         'water people song film game team state number part name place answer question list give tell write '
         'contract law party agreement term notice payment shall any each provide section').split()
SPECIAL = ['<unk>', '<s>', '</s>']


def _snapshot(root, repo_id):
    base = os.path.join(root, 'hub', 'models--' + repo_id.replace('/', '--'))
    snap = os.path.join(base, 'snapshots', SNAP)
    os.makedirs(snap, exist_ok=True)
    os.makedirs(os.path.join(base, 'refs'), exist_ok=True)
    with open(os.path.join(base, 'refs', 'main'), 'w') as f:
        f.write(SNAP)
    return snap


def _vit(hf):
    import torch
    from transformers import ViTConfig, ViTForImageClassification, ViTImageProcessor
    snap = _snapshot(hf, 'google/vit-base-patch16-224-in21k')
    torch.manual_seed(0)
    ViTForImageClassification(ViTConfig(hidden_size=32, num_hidden_layers=12, num_attention_heads=2,
                                        intermediate_size=64, image_size=32, patch_size=16, num_labels=2)
                              ).save_pretrained(snap)
    ViTImageProcessor(size={'height': 32, 'width': 32}).save_pretrained(snap)


def _bert(hf, tmp):
    import torch
    from transformers import BertConfig, BertModel, BertTokenizerFast
    snap = _snapshot(hf, 'bert-base-uncased')
    vocab = os.path.join(tmp, 'vocab.txt')
    with open(vocab, 'w') as f:
        f.write('\n'.join(['[PAD]', '[UNK]', '[CLS]', '[SEP]', '[MASK]'] + list(dict.fromkeys(WORDS))) + '\n')
    tok = BertTokenizerFast(vocab_file=vocab, do_lower_case=True)
    tok.save_pretrained(snap)
    torch.manual_seed(0)
    # a base checkpoint without a task head, as the real bert-base-uncased (the head is created at setup)
    BertModel(BertConfig(vocab_size=len(tok), hidden_size=32, num_hidden_layers=4, num_attention_heads=2,
                         intermediate_size=64, max_position_embeddings=512)).save_pretrained(snap)


def _word_tokenizer():
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders
    from transformers import PreTrainedTokenizerFast
    vocab = {w: i for i, w in enumerate(SPECIAL + sorted(set(WORDS) | set('#:.,?!'.split() + ['###', 'Below',
             'instruction', 'describes', 'task.', 'Write', 'response', 'appropriately', 'completes', 'request.',
             'Instruction:', 'Response:', 'Input:', 'paired', 'input', 'provides', 'further', 'context.', 'that'])))}
    tk = Tokenizer(models.WordLevel(vocab=vocab, unk_token='<unk>'))
    tk.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
    tk.decoder = decoders.WordPiece(prefix='##')   # joins tokens with single spaces
    t = PreTrainedTokenizerFast(tokenizer_object=tk, unk_token='<unk>', bos_token='<s>', eos_token='</s>',
                                model_input_names=['input_ids', 'attention_mask'])   # as the LLaMA / OPT tokenizers
    return t


def _llms(hf, n_layers=4):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM, OPTConfig, OPTForCausalLM
    tok = _word_tokenizer()
    for repo, make in (('datajuicer/LLaMA-1B-dj-refine-150B',
                        lambda v: LlamaForCausalLM(LlamaConfig(vocab_size=v, hidden_size=32, intermediate_size=64,
                                                               num_hidden_layers=n_layers, num_attention_heads=2,
                                                               max_position_embeddings=1024, pad_token_id=0,
                                                               bos_token_id=1, eos_token_id=2))),
                       ('facebook/opt-1.3b',
                        lambda v: OPTForCausalLM(OPTConfig(vocab_size=v, hidden_size=32, ffn_dim=64,
                                                           num_hidden_layers=n_layers, num_attention_heads=2,
                                                           word_embed_proj_dim=32, max_position_embeddings=1024,
                                                           pad_token_id=0, bos_token_id=1, eos_token_id=2)))):
        snap = _snapshot(hf, repo)
        torch.manual_seed(0)
        make(len(tok)).save_pretrained(snap)
        tok.save_pretrained(snap)


def _sentence(rng, n):
    return ' '.join(rng.choice(WORDS, n))


def _datasets(local):
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Image, Value
    from PIL import Image as PILImage
    rng = np.random.RandomState(0)
    # LEDGAR (lex_glue / ledgar columns: text, label in 0..99)
    def led(n):
        return Dataset.from_dict({'text': [_sentence(rng, 30) for _ in range(n)],
                                  'label': [int(i % 10) for i in range(n)]},
                                 features=Features({'text': Value('string'), 'label': ClassLabel(num_classes=100)}))
    DatasetDict({'train': led(200), 'test': led(40)}).save_to_disk(os.path.join(local, 'ledgar'))
    # DomainNet_FL columns: image, label (ClassLabel), domain (int)
    names = [f'c{i}' for i in range(6)]

    def dn(n):
        ims = [PILImage.fromarray(rng.randint(0, 255, (40, 40, 3), dtype=np.uint8)) for _ in range(n)]
        return Dataset.from_dict({'image': ims, 'label': [i % 6 for i in range(n)],
                                  'domain': [(i // 6) % 2 for i in range(n)]},
                                 features=Features({'image': Image(), 'label': ClassLabel(names=names),
                                                    'domain': Value('int64')}))
    DatasetDict({'train': dn(240), 'test': dn(24)}).save_to_disk(os.path.join(local, 'domainnet121'))
    cats = ['open_qa', 'classification', 'summarization', 'brainstorming']

    def inst(n, keys):
        rows = {k: [] for k in keys}
        for i in range(n):
            rows[keys[0]].append(_sentence(rng, 6))
            rows[keys[1]].append(_sentence(rng, 5) if i % 2 else '')
            rows[keys[2]].append(_sentence(rng, 6))
            rows['category'].append(cats[i % 4])
        return Dataset.from_dict(rows)
    ni = ('instruction', 'input', 'output', 'category')
    DatasetDict({'train': inst(160, ni), 'test': inst(12, ni)}).save_to_disk(os.path.join(local, 'natural_instruction'))
    do = ('instruction', 'context', 'response', 'category')
    DatasetDict({'train': inst(160, do), 'test': inst(12, do)}).save_to_disk(os.path.join(local, 'dolly15k'))


ACCURACY = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'fixtures', 'evaluate_accuracy_v0.4.0.py')


def install_accuracy(cwd):
    """test.test_vit calls evaluate.load('accuracy'), which first looks for ./accuracy/accuracy.py in the working
    directory: put the real metric script of evaluate v0.4.0 there (huggingface/evaluate, metrics/accuracy, tag
    v0.4.0, Apache-2.0), as the hub would serve it. On the cluster the HF cache already holds it."""
    import shutil
    os.makedirs(os.path.join(str(cwd), 'accuracy'), exist_ok=True)
    shutil.copy(ACCURACY, os.path.join(str(cwd), 'accuracy', 'accuracy.py'))


def build(root):
    root = str(root)
    hf, local = os.path.join(root, 'hf'), os.path.join(root, 'stage_c_local')
    if not os.path.isfile(os.path.join(root, '.built')):
        os.makedirs(hf, exist_ok=True)
        _vit(hf)
        _bert(hf, root)
        _llms(hf)
        _datasets(local)
        open(os.path.join(root, '.built'), 'w').close()
    return {'HF_HOME': hf, 'HF_HUB_OFFLINE': '1', 'TRANSFORMERS_OFFLINE': '1', 'HF_DATASETS_OFFLINE': '1',
            'STAGE_C_LOCAL': local, 'CUDA_VISIBLE_DEVICES': ''}


# overrides that make a Stage C config run in seconds on CPU (appended to a copy of the real config)
TINY = {
    'image': "num_users = 10\nnum_selected_users = 4\nbatch_size = 8\nround = 2\nstage_c_fim_size = 16\n"
             "fim_prior_epoch = 0\nfim_every_iter = 1\npat_num_cls = 3\n",
    'text_cls': "num_users = 10\nnum_selected_users = 4\nbatch_size = 4\nround = 2\nfim_prior_epoch = 0\n"
                "fim_every_iter = 1\nlora_layer = 4\nheterogeneous_group0_lora = 2\nheterogeneous_group1_lora = 3\n"
                "heterogeneous_group2_lora = 4\nlayer_prob = ['1/3', '1/6', '1/6', '1/3']\npat_num_cls = 3\n",
    'causal_lm': "num_users = 10\nnum_selected_users = 4\nbatch_size = 2\nround = 3\nstage_c_fim_size = 8\n"
                 "fim_prior_epoch = 0\nfim_every_iter = 1\nlora_layer = 4\nheterogeneous_group0_lora = 2\n"
                 "heterogeneous_group1_lora = 3\nheterogeneous_group2_lora = 4\n"
                 "layer_prob = ['1/3', '1/6', '1/6', '1/3']\nstage_c_eval_limit = 4\nstage_c_gen_batch = 2\n"
                 "pat_num_cls = 2\n",
}
