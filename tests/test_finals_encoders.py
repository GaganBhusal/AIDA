from pathlib import Path

import pytest
import torch

from aida_nsl.config import load_config
from aida_nsl.models.track1_model import Track1Translator
from aida_nsl.models.track2_model import Track2Classifier


@pytest.mark.parametrize("arch", ["quartznet", "region_stgcn"])
@torch.inference_mode()
def test_finals_encoder_transfer_and_padding(arch, tmp_path):
    configs = Path(__file__).resolve().parents[1] / "configs/finals"
    recognition = Track2Classifier(830, 5, load_config(configs / f"{arch}-track2.yaml").model).eval()
    translation = Track1Translator(830, 10, load_config(configs / f"{arch}-track1.yaml").model).eval()
    checkpoint = tmp_path / "recognition.pt"
    torch.save({"model_state_dict": recognition.state_dict()}, checkpoint)
    translation.load_pretrained_encoder(checkpoint, strict=True)

    x = torch.randn(2, 13, 830)
    mask = torch.arange(13)[None, :] < torch.tensor([[5], [13]])
    features, out_mask = translation.encoder(x, mask)
    single, _ = recognition.encoder(x[:1, :5])
    torch.testing.assert_close(single, features[:1, :5], rtol=1e-4, atol=1e-5)
    assert torch.equal(mask, out_mask)
    assert torch.count_nonzero(features[~mask]) == 0
    assert recognition(x, mask).shape == (2, 5)
    _, _, ctc = translation.encode(x, mask)
    assert ctc.shape == (2, 13, 10) and ctc.isfinite().all()
