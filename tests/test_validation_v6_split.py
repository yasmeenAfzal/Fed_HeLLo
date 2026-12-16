"""V6b checker (scripts/validation/v6_split.py) on a fake CIFAR-shaped dataset with planted pixel duplicates.

test_v6_split_pixel_duplicates_are_facts   identical images at different indices (inside train, train vs test, inside
                                           test) are reported as dataset facts and do not fail the check
test_v6_split_index_overlap_fails          a hold-out that is not removed from the training split (same index in the
                                           hold-out and in a client) fails the check
"""
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / 'scripts' / 'validation'))


def _fake_cifar(n_train=200, n_test=5):
    from datasets import ClassLabel, Dataset, DatasetDict, Features, Image as HFImage, Value
    from PIL import Image
    rs = np.random.RandomState(7)
    feats = Features({'img': HFImage(), 'fine_label': ClassLabel(names=[f'c{i}' for i in range(100)]),
                      'coarse_label': Value('int64')})

    def arrays(n):
        lab = np.repeat(np.arange(100), n)
        rs.shuffle(lab)
        return rs.randint(0, 255, (len(lab), 8, 8, 3), dtype=np.uint8), lab

    xtr, ytr = arrays(n_train)
    xte, yte = arrays(n_test)
    for k in range(0, 400, 2):   # 200 duplicates inside the training split (some land in hold-out vs client)
        xtr[k + 1] = xtr[k]
    xte[0] = xtr[5]          # a training image equal to a test image
    xte[2] = xte[1]          # duplicate inside the test split

    def ds(x, y):
        return Dataset.from_dict({'img': [Image.fromarray(a) for a in x], 'fine_label': y.tolist(),
                                  'coarse_label': [0] * len(y)}, features=feats)
    return DatasetDict(train=ds(xtr, ytr), test=ds(xte, yte))


@pytest.fixture
def fake(monkeypatch):
    import transformers
    import utils.data_pre_process as dpp
    import v6_split
    data = _fake_cifar()
    monkeypatch.setattr(dpp, 'load_dataset', lambda name, *a, **k: data)
    monkeypatch.setattr(transformers.AutoImageProcessor, 'from_pretrained',
                        staticmethod(lambda name, **kw: transformers.ViTImageProcessor(size={'height': 16, 'width': 16})))
    v6_split._FULL.clear()
    del v6_split._FULL_H[:]
    v6_split._cache_load_dataset()
    yield v6_split
    v6_split._FULL.clear()
    del v6_split._FULL_H[:]


def test_v6_split_pixel_duplicates_are_facts(fake):
    msgs = []
    assert fake.check_group('main', 0, ['fedprism', 'fedhello'], out=msgs.append), '\n'.join(msgs)
    text = '\n'.join(msgs)
    assert 'reproduces the code\'s sets (pixel check): train True, FIM True, hold-out True' in text
    assert '-> disjoint' in text
    assert '1 duplicate image(s) inside the test split' in text
    assert '200 extra copies inside the training split' in text
    n = int(text.split('DIFFERENT index in client data: ')[1].split()[0])
    assert n > 0 and '~' in text   # duplicates across hold-out and clients are listed by index pair, not failed


def test_v6_split_index_overlap_fails(fake, monkeypatch):
    real = np.setdiff1d
    monkeypatch.setattr(np, 'setdiff1d', lambda a, b, *x, **k: np.asarray(a) if len(a) > 1000 else real(a, b, *x, **k))
    msgs = []
    assert not fake.check_group('main', 0, ['fedprism'], out=msgs.append)
    assert any('OVERLAP' in m for m in msgs), '\n'.join(msgs)
