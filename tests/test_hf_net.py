"""Our definitions of transformers' networks (`shared/hf_net`, the families' `net.py`) against transformers' own.

Small random networks in float32 on the CPU: the same state dict, the same outputs.
"""

from __future__ import annotations

import json
import sys

import pytest
import torch

from fastforks.detection.models.grounding_dino.net import GroundingDino
from fastforks.detection.models.grounding_dino.params import phrase_masks
from fastforks.detection.models.lwdetr.model import Network as LwDetrForward
from fastforks.detection.models.lwdetr.net import LwDetr
from fastforks.detection.models.owlv2.net import Owlv2
from fastforks.promptable_segmentation.models.clipseg.net import ClipSeg
from fastforks.segmentation.models.eomt.model import _Net as EomtForward
from fastforks.segmentation.models.eomt.net import Eomt
from fastforks.segmentation.models.segformer.model import _Net as SegformerForward
from fastforks.segmentation.models.segformer.net import Segformer
from fastforks.shared import hf_net
from fastforks.shared.hf_net.clip import Clip, Siglip
from fastforks.shared.maskformer import MaskFormer
from fastforks.shared.maskformer.net import Mask2Former, OneFormer
from fastforks.vision_language.models.florence2.net import Florence2

pytestmark = pytest.mark.slow  # the import of transformers: 3 s


@pytest.fixture(scope="module")
def tf():
    return pytest.importorskip("transformers")


def _pair(cls, theirs, tied=(), **config):
    """transformers' network with random weights and ours with the same ones.

    `tied`: prefixes of repeated tensors, `config`: more entries of its config.
    """
    torch.manual_seed(0)
    theirs = theirs.eval()
    with torch.no_grad():
        for p in theirs.parameters():
            if p.dim() > 1:  # no zero-initialised heads
                p.normal_(0, 1 / p[0].numel() ** 0.5)
            else:
                p.add_(0.05 * torch.randn_like(p))
    config = {**json.loads(json.dumps(theirs.config.to_dict())), **config}
    ours = cls(hf_net.read_config(config, cls.DEFAULTS)).eval()
    keys = ours.load_state_dict(hf_net.renamed(cls, theirs.state_dict()), strict=False)
    assert not keys.missing_keys
    assert [k for k in keys.unexpected_keys if not k.startswith((*cls.UNUSED, *tied))] == []
    return theirs, ours


def _same(got, want, rtol=1e-4):
    assert got.shape == want.shape
    assert (got - want).abs().max() <= rtol * want.abs().max()


VIT = {"hidden_size": 32, "num_hidden_layers": 2, "num_attention_heads": 2, "intermediate_size": 64}
SWIN = {"embed_dim": 32, "depths": [2, 2, 2, 2], "num_heads": [1, 2, 4, 8], "window_size": 5}


def _swin(tf):
    return tf.SwinConfig(**SWIN, out_features=["stage1", "stage2", "stage3", "stage4"])


@torch.no_grad()
def test_segformer(tf):
    c = tf.SegformerConfig(hidden_sizes=[8, 16, 40, 64], decoder_hidden_size=32, num_labels=7)
    theirs, ours = _pair(Segformer, tf.SegformerForSemanticSegmentation(c))
    x = torch.randn(2, 3, 96, 128)
    got = SegformerForward(ours, torch.float32, kernels=False)(x)
    _same(got.permute(0, 3, 1, 2), theirs(x).logits)


@pytest.mark.parametrize("arch", ["Eomt", "EomtDinov3"])
@torch.no_grad()
def test_eomt(tf, arch):
    kw = {"image_size": 64, "patch_size": 16, "num_blocks": 1, "num_queries": 5, "num_labels": 7, **VIT}
    theirs, ours = _pair(
        Eomt,
        getattr(tf, f"{arch}ForUniversalSegmentation")(getattr(tf, f"{arch}Config")(**kw)),
        rope_theta=100.0,
    )
    theirs.attn_mask_probs.zero_()  # as in every checkpoint: masks only in training
    x = torch.randn(1, 3, 64, 64)
    want = theirs(x)
    ours.attn_mask_probs.zero_()
    masks, classes = EomtForward(ours, torch.float32, res_scale=1.0, kernels=False)(x)
    _same(masks, want.masks_queries_logits)
    _same(classes, want.class_queries_logits)


def _clip_config(tf, name="CLIP", **kw):
    text = {**VIT, "vocab_size": 99, "max_position_embeddings": 12, "eos_token_id": 98, "bos_token_id": 97}
    vision = {**VIT, "image_size": 64, "patch_size": 16}
    return getattr(tf, f"{name}Config")(text_config=text, vision_config=vision, **kw)


IDS = torch.tensor([[97, 3, 8, 21, 98, 0], [97, 7, 5, 98, 0, 0]])


@torch.no_grad()
def test_clip(tf):
    theirs, ours = _pair(Clip, tf.CLIPModel(_clip_config(tf, projection_dim=24)))
    x = torch.randn(2, 3, 64, 64)
    want = theirs(input_ids=IDS, pixel_values=x)
    _same(torch.nn.functional.normalize(ours.image_features(x)), want.image_embeds)
    _same(torch.nn.functional.normalize(ours.text_features(IDS)), want.text_embeds)


@torch.no_grad()
def test_siglip(tf):
    theirs, ours = _pair(Siglip, tf.SiglipModel(_clip_config(tf, "Siglip")))
    x, ids = torch.randn(2, 3, 64, 64), torch.randint(1, 90, (2, 12))
    want = theirs(input_ids=ids, pixel_values=x)
    _same(torch.nn.functional.normalize(ours.image_features(x)), want.image_embeds)
    _same(
        torch.nn.functional.normalize(ours.text_model(ours.text_model.embeddings.token_embedding(ids))),
        want.text_embeds,
    )


@torch.no_grad()
def test_clipseg_and_owlv2_weights(tf):
    """The same names and shapes (`_pair` loads strictly); the goldens check their forward passes, which take texts."""
    _pair(
        ClipSeg,
        tf.CLIPSegForImageSegmentation(
            _clip_config(tf, "CLIPSeg", extract_layers=[0, 1], use_complex_transposed_convolution=True)
        ),
    )
    _pair(Owlv2, tf.Owlv2ForObjectDetection(_clip_config(tf, "Owlv2")))


@torch.no_grad()
def test_lwdetr(tf):
    vit = tf.LwDetrViTConfig(
        hidden_size=32, num_hidden_layers=4, num_attention_heads=2, pretrain_image_size=64, window_block_indices=[0, 2],
        out_indices=[2, 4], num_windows=4,
    )  # fmt: skip
    c = tf.LwDetrConfig(
        backbone_config=vit, d_model=32, decoder_ffn_dim=64, decoder_layers=2, num_queries=6, num_labels=7,
        decoder_self_attention_heads=2, decoder_cross_attention_heads=4, projector_scale_factors=[2.0, 0.5],
    )  # fmt: skip
    theirs, ours = _pair(LwDetr, tf.LwDetrForObjectDetection(c))
    x = torch.randn(1, 3, 128, 128)
    want = theirs(x)
    logits, boxes = LwDetrForward(ours)(x)
    _same(logits, want.logits)
    _same(boxes, want.pred_boxes)


@pytest.mark.parametrize("size", [(64, 96), (160, 224)])
@pytest.mark.parametrize("prepared", [False, True])
@torch.no_grad()
def test_mask2former(tf, size, prepared):
    c = tf.Mask2FormerConfig(
        backbone_config=_swin(tf), feature_size=64, mask_feature_size=64, hidden_dim=64, encoder_feedforward_dim=96,
        encoder_layers=2, decoder_layers=5, num_attention_heads=4, dim_feedforward=80, num_queries=9, num_labels=7,
    )  # fmt: skip
    theirs, ours = _pair(Mask2Former, tf.Mask2FormerForUniversalSegmentation(c))
    x = torch.randn(1, 3, *size)
    want = theirs(x)
    masks, classes = (MaskFormer(ours, torch.float32, kernels=False) if prepared else ours)(x)
    _same(masks, want.masks_queries_logits)
    _same(classes, want.class_queries_logits)


@torch.no_grad()
def test_oneformer(tf):
    c = tf.OneFormerConfig(
        backbone_config=_swin(tf), conv_dim=64, mask_dim=64, hidden_dim=64, encoder_feedforward_dim=96, num_queries=9,
        encoder_layers=2, decoder_layers=5, num_attention_heads=4, dim_feedforward=80, num_labels=7, task_seq_len=5,
        text_encoder_width=32, text_encoder_num_layers=1, text_encoder_vocab_size=50, text_encoder_context_length=5,
        is_training=False,
    )  # fmt: skip
    theirs, ours = _pair(OneFormer, tf.OneFormerForUniversalSegmentation(c))
    x, ids = torch.randn(1, 3, 160, 224), [4, 8, 2]
    want = theirs(x, task_inputs=torch.tensor([[*ids, 0, 0]]))
    masks, classes = MaskFormer(ours, torch.float32, kernels=False, task_inputs=ids)(x)
    _same(masks, want.masks_queries_logits)
    _same(classes, want.class_queries_logits)


@pytest.mark.parametrize("mm", [False, True])
@torch.no_grad()
def test_grounding_dino(tf, mm, monkeypatch):
    kind = "MMGroundingDino" if mm else "GroundingDino"
    text = tf.BertConfig(**VIT, vocab_size=1100, max_position_embeddings=32)
    c = getattr(tf, f"{kind}Config")(
        backbone_config=tf.SwinConfig(**SWIN, out_indices=[2, 3, 4]), text_config=text, d_model=64, num_queries=9,
        encoder_layers=2, encoder_ffn_dim=128, encoder_attention_heads=4, decoder_layers=3, decoder_ffn_dim=128,
        decoder_attention_heads=4, max_text_len=32,
    )  # fmt: skip
    theirs, ours = _pair(
        GroundingDino,
        getattr(tf, f"{kind}ForObjectDetection")(c),
        tied=() if mm else [f"model.decoder.bbox_embed.{i}." for i in (1, 2)],
        decoder_bbox_embed_share=not mm,  # as in the checkpoints
    )
    module = sys.modules[type(theirs).__module__]
    sines = module.encode_sinusoidal_position_embedding
    # transformers 5.19 truncates the sines of integer position ids to integers; 4.57 and 5.27 do not, nor the authors
    monkeypatch.setattr(module, "encode_sinusoidal_position_embedding", lambda x, *a, **kw: sines(x.float(), *a, **kw))
    x, ids = torch.randn(1, 3, 128, 160), [101, 7, 8, 1012, 9, 1012, 102]
    mask, pos = (torch.from_numpy(v)[None] for v in phrase_masks(ids, {101, 102, 1012, 1029}))
    # and its position ids are 0 at the separators, again unlike the others
    monkeypatch.setattr(module, "generate_masks_with_special_tokens_and_transfer_map", lambda *_: (mask, pos))
    want = theirs(pixel_values=x, input_ids=torch.tensor([ids]), attention_mask=torch.ones(1, len(ids)).long())
    m = ours.model
    words = m.text_projection(m.text_backbone(torch.tensor([ids]), mask, pos))
    y, ref, words = m.condition(m.visual(x), words, mask, pos)
    _same((m.decoder.box_head(-1)(y) + ref.logit(eps=1e-5)).sigmoid(), want.pred_boxes)
    logits = y @ words.mT
    if mm:
        logits = logits / 8 + m.decoder.class_embed[-1].bias
    _same(logits, want.logits[..., : len(ids)])


@torch.no_grad()
def test_florence2_vision(tf):
    vision = tf.Florence2VisionConfig(
        depths=(1, 2, 1, 1), embed_dim=(16, 32, 64, 64), num_heads=(1, 2, 4, 4), num_groups=(1, 2, 4, 4), window_size=5,
        projection_dim=32,
    )  # fmt: skip
    sizes = {f"{side}_{k}": 2 for side in ("encoder", "decoder") for k in ("layers", "attention_heads")}
    text = tf.BartConfig(vocab_size=50, d_model=32, max_position_embeddings=40, **sizes)
    c = tf.Florence2Config(vision_config=vision, text_config=text, image_token_id=49)
    repeated = [f"model.language_model.{side}.embed_tokens." for side in ("encoder", "decoder")]
    theirs, ours = _pair(Florence2, tf.Florence2ForConditionalGeneration(c), tied=["lm_head.", *repeated])
    x = torch.randn(1, 3, 128, 192)
    _same(ours.vision(x), theirs.get_image_features(x).pooler_output)
