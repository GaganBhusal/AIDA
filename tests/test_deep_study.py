"""Small, data-independent safety checks for both tasks."""
from collections import Counter
from pathlib import Path
import sys
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/'scripts'))
from deep_compare import rec_draws
from deep_decode import vote, fuse
from deep_density import penalty
from deep_rec import negative_loss, augment
from deep_strict import participant_splits
from deep_text import SegmentTranslator, synthetic, distort


def test_synthetic_words_match_time_and_targets():
    torch.manual_seed(37)
    labels = torch.arange(24)
    gallery = labels.float()[:, None, None].expand(-1, 48, 4)
    for variable in (False, True):
        x, words, clock = synthetic(gallery, labels, 64, variable)
        lengths = (words != -100).sum(1)
        assert (lengths.min(), lengths.max()) == ((2, 7) if variable else (4, 4))
        pos = (clock * lengths[:, None]).long()
        torch.testing.assert_close(words.gather(1, pos).float(), x[:, :, 0])
        assert (clock.diff() > 0).all()
        _, warped = distort(x, clock)
        assert (warped.diff() > 0).all()


def test_clock_cannot_reorder_frames():
    x = torch.randn(3, 96, 328)
    for adaptive in (False, True):
        model = SegmentTranslator(30, adaptive).eval()
        h, c = model.encode(x)
        assert (c.diff() > 0).all() and c.min() > 0 and c.max() < 1
        assert model.decode(h, c, torch.tensor([2, 6, 11])).shape == (3, 11, 30)


def test_trained_memory_ignores_unseen_and_same_label():
    g = torch.ones(2, 3)
    y = torch.tensor([1, 1, 2])
    seen = torch.tensor([True, True, False])
    bank = torch.full((3, 3), 20.)
    ix = torch.tensor([0, 1])
    assert negative_loss(g, y, bank, seen, ix).item() == 0
    assert negative_loss(g, y, bank, ~seen, ix).item() > 0


def test_density_excludes_same_class_and_self():
    m = torch.tensor([[1., .99, .2], [.99, 1., .5], [.2, .5, 1.]])
    torch.testing.assert_close(penalty(m, torch.tensor([2, 2, 1]), 1), torch.tensor([.1, .25, .25]))


def test_mask_is_local_and_time_is_monotone():
    x = torch.arange(48.).view(1, 48, 1).expand(12, 48, 3)
    _, clean, hidden = augment(x, x)
    assert (clean[:, :, 0].diff() >= 0).all()
    assert ((hidden.sum(1) >= 4) & (hidden.sum(1) <= 7)).all()


def test_voting_uses_words_instead_of_ids():
    v = np.array(['a', 'b'])
    p = np.array([[.8, .2]])
    i = np.array([[0, 1]])
    result = vote([v, v[::-1]], [i, 1-i], [p, p], 1)
    assert result == [Counter(a=.8, b=.2)]
    assert fuse(result, [Counter(c=1.)]) == [Counter(a=.4, b=.1, c=.5)]


def test_strict_gallery_excludes_participant_and_unsupported_queries():
    df = pd.DataFrame(dict(participant_id=[0]*11+[1]*10, label_id=[7]*10+[8]+[7]*10))
    splits = list(participant_splits(df))
    assert len(splits) == 2
    for _, train, val, labels in splits:
        assert len(val) == 10 and 10 not in val
        assert not set(df.iloc[train].participant_id) & set(df.iloc[val].participant_id)


def test_bootstrap_macro_f1_matches_manual_resampling():
    p, y = np.array([3, 3, 0, 0, 2]), np.array([0, 1, 0, 1, 2])
    w = np.array([[1, 1, 1, 1, 1], [2, 0, 1, 2, 0], [0, 0, 0, 0, 5]])
    for counts, value in zip(w, rec_draws(p, y, w)):
        a, b = np.repeat(p, counts), np.repeat(y, counts)
        assert np.isclose(value, .4*(a == b).mean() + .6*f1_score(b, a, average='macro'))


def test_character_decoder_stops_and_does_not_emit_padding():
    from deep_char import Speller
    net = Speller(6).eval()
    x = torch.zeros(4, 192)
    with torch.no_grad():
        net.head.weight.zero_()
        net.head.bias.zero_()
        net.head.bias[0] = 100.
        net.head.bias[1] = 99.
        net.head.bias[2] = 5.
        assert net.spell(x, list('abc'), 5) == ['']*4
        net.head.bias[4] = 8.
        assert net.spell(x, list('abc'), 5) == ['bbbbb']*4
