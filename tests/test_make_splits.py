import os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..', 'src'))
import pandas as pd
from make_splits import stratified_split


def fake(n_classes=5, per=20):
    rows = [(f'b{c}_{i}', c, 1) for c in range(n_classes) for i in range(per)]
    df = pd.DataFrame(rows, columns=['image_name', 'label', 'species'])
    return df


def test_no_overlap_and_all_classes():
    df = fake()
    tr, va = stratified_split(df, 0.2, 42)
    assert len(tr) + len(va) == len(df)
    assert not set(tr.image_name) & set(va.image_name)
    assert set(tr.label) == set(va.label) == set(df.label)


def test_stratified_counts():
    tr, va = stratified_split(fake(), 0.25, 1)
    assert (va.groupby('label').size() == 5).all()


def test_reproducible():
    a, _ = stratified_split(fake(), 0.2, 7)
    b, _ = stratified_split(fake(), 0.2, 7)
    assert a.equals(b)
