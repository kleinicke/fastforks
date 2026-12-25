"""`fastforks.compat.rembg` / `controlnet_aux`: names, licences, argument handling, drawing (no weights, no GPU)."""

import io

import numpy as np
import pytest
import torch
from PIL import Image

from fastforks._core import registry
from fastforks._core.errors import ArgumentError
from fastforks.compat import controlnet_aux as ca
from fastforks.compat import rembg as rb


class _Stub(rb.BaseSession):
    """A session whose mask is the left half of the image."""

    def __init__(self):
        self.model_name = "stub"

    def predict(self, img, *args, **kwargs):  # noqa: ARG002
        m = np.zeros((img.height, img.width), np.uint8)
        m[:, : img.width // 2] = 255
        return [Image.fromarray(m, mode="L")]


def _img(w=40, h=30):
    return Image.fromarray(np.random.default_rng(0).integers(0, 255, (h, w, 3), dtype=np.uint8))


def test_session_names_map_to_matting_models_and_non_commercial_are_labelled():
    cards = registry.cards("matting")
    for name, model in rb.SESSIONS.items():
        card, v = cards[model]
        commercial = card.status(v).commercial == "yes"
        assert commercial == (name not in rb.NONCOMMERCIAL), name
    assert rb.SESSIONS[rb._DEFAULT] == "birefnet"  # the default is commercial


def test_unknown_session_name_lists_the_available_ones():
    with pytest.raises(ValueError, match="birefnet-general"):
        rb.new_session("silueta")


def test_remove_keeps_the_input_type():
    s, im = _Stub(), _img()
    out = rb.remove(im, session=s)
    assert isinstance(out, Image.Image)
    assert out.mode == "RGBA"
    assert np.asarray(out)[:, 20:].sum() == 0  # background pixels are zeroed, as rembg's cutout
    assert isinstance(rb.remove(np.asarray(im), session=s), np.ndarray)
    buf = io.BytesIO()
    im.save(buf, "PNG")
    assert Image.open(io.BytesIO(rb.remove(buf.getvalue(), session=s))).size == im.size


def test_remove_only_mask_putalpha_bgcolor():
    s, im = _Stub(), _img()
    mask = rb.remove(im, session=s, only_mask=True)
    assert mask.mode == "L"
    assert np.asarray(mask)[:, :20].min() == 255
    keep = np.asarray(rb.remove(im, session=s, putalpha=True))
    assert (keep[:, 20:, :3] == np.asarray(im)[:, 20:]).all()  # colours kept, alpha 0
    assert keep[:, 20:, 3].max() == 0
    red = np.asarray(rb.remove(im, session=s, bgcolor=(255, 0, 0, 255)))
    assert (red[:, 25:] == (255, 0, 0, 255)).all()


def test_post_process_mask_opens_and_thresholds():
    m = np.zeros((40, 40), np.uint8)
    m[10:30, 10:30] = 255
    m[2, 2] = 255  # a speck is removed by the opening
    out = rb._post_process(m)
    assert set(np.unique(out)) <= {0, 255}
    assert out[2, 2] == 0
    assert out[20, 20] == 255


def test_trimap_has_three_levels():
    m = np.zeros((40, 40), np.uint8)
    m[:, :20] = 255
    m[:, 20:25] = 128
    t = rb._trimap(m, 240, 10, 4)
    assert set(np.unique(t)) == {0, 128, 255}
    assert t[20, 0] == 255
    assert t[20, 39] == 0
    assert t[20, 22] == 128


def test_decontaminate_takes_the_old_background_out():
    """A red object on green with a half-transparent edge: the edge turns red, the mask stays."""
    red, green = np.array([200, 0, 0]), np.array([0, 200, 0])
    alpha = np.full((30, 40), 255, np.uint8)
    alpha[:, 20:22], alpha[:, 22:] = 128, 0
    a = alpha[..., None] / 255
    img = Image.fromarray((a * red + (1 - a) * green).round().astype(np.uint8))

    class Session:
        def predict(self, _img: Image.Image) -> list[Image.Image]:
            return [Image.fromarray(alpha)]

    plain, clean = (
        np.asarray(rb.remove(img, session=Session(), decontaminate=d, putalpha=True)) for d in (False, True)
    )
    assert np.array_equal(plain[..., 3], alpha)
    assert np.array_equal(clean[..., 3], alpha)
    assert plain[15, 21, :3].tolist() == [100, 100, 0]
    np.testing.assert_allclose(clean[15, 21, :3], red, atol=6)
    np.testing.assert_allclose(clean[15, 5, :3], red, atol=1)


def test_unsupported_arguments_raise():
    with pytest.raises(ArgumentError, match="vitmatte_model"):
        rb._vitmatte(_img(), Image.new("L", (40, 30)), "tiny-x", 240, 10, 10)
    with pytest.raises(ArgumentError, match="small-composition-1k"):  # other weights than asked for: not silently
        rb._vitmatte(_img(), Image.new("L", (40, 30)), "small-distinctions-646", 240, 10, 10)


@pytest.mark.parametrize("name", ["LeresDetector", "NormalBaeDetector", "SamDetector", "CannyDetector"])
def test_controlnet_aux_classes_without_a_model_raise(name):
    with pytest.raises(NotImplementedError, match=name):
        getattr(ca, name)


def test_controlnet_aux_models_exist_and_licences_are_labelled():
    for cls in (ca.HEDdetector, ca.MLSDdetector, ca.TEEDdetector, ca.AnylineDetector, ca.PidiNetDetector):
        card, v = registry.cards("edges")[cls.model_id]
        assert card.status(v).commercial == ("no" if cls is ca.PidiNetDetector else "yes"), cls
    for cls in (ca.LineartDetector, ca.LineartAnimeDetector):
        assert cls.model_id in registry.cards("edges")
    for task, model in (("depth", ca.MidasDetector.model_id), ("depth", ca.ZoeDetector.model_id)):
        card, v = registry.cards(task)[model]
        assert card.status(v).commercial == "yes"
    assert {"rtmw-x"} <= set(registry.cards("pose"))
    assert {"rtmdet-m-person"} <= set(registry.cards("detection"))


def test_from_pretrained_is_lazy_and_ignores_the_weight_repo():
    d = ca.HEDdetector.from_pretrained("lllyasviel/Annotators", filename="x.pth", cache_dir="/nonexistent")
    assert isinstance(d, ca.HEDdetector)
    assert d.to("cuda") is d


def test_target_size_is_controlnet_auxs_resize_image():
    assert ca._target_size(640, 960, 512) == (512, 768)
    assert ca._target_size(300, 400, 512) == (512, 704)  # 1.0 x 512 / 300 * 400 = 682.7 -> 704


def test_output_type_is_validated():
    with pytest.raises(ArgumentError, match="output_type"):
        ca._prep(_img(), "jpg")


def test_pose_drawing_uses_the_openpose_colours():
    xy = np.zeros((1, 133, 2), np.float32)
    xy[0, :17] = np.linspace([20, 20], [100, 160], 17)
    xy[0, 91:112] = np.linspace([10, 120], [60, 150], 21)
    c = np.ones((1, 133), np.float32)
    body = ca._draw_pose(xy, c, (200, 128), body=True, hands=False, face=False, thr=0.3)
    assert body.shape == (200, 128, 3)
    assert body.any()
    both = ca._draw_pose(xy, c, (200, 128), body=True, hands=True, face=False, thr=0.3)
    assert (both != body).any()  # the hand adds pixels
    none = ca._draw_pose(xy, c * 0.1, (200, 128), body=True, hands=True, face=True, thr=0.3)
    assert not none.any()  # below the score threshold nothing is drawn


def test_pose_drawing_follows_controlnet_auxs_rules():
    """controlnet_aux's `dwpose/util.py`: joint order, neck, limb pairs and colours x 0.6, hands and face."""
    xy = np.zeros((1, 133, 2), np.float32)
    head = [(200, 40), (215, 25), (185, 25), (235, 35), (165, 35)]
    arms = [(260, 100), (140, 100), (290, 180), (110, 180), (300, 260), (100, 260)]
    legs = [(235, 280), (165, 280), (240, 380), (160, 380), (245, 480), (155, 480)]
    xy[0, :17] = [*head, *arms, *legs]
    xy[0, 91:93] = [(330, 260), (370, 260)]  # the first edge of the left hand
    xy[0, 60] = (200, 60)  # one face point
    c = np.zeros((1, 133), np.float32)
    c[0, [*range(17), 60, 91, 92]] = 1  # only these are drawn
    out = ca._draw_pose(xy, c, (520, 400), body=True, hands=True, face=True, thr=0.3)

    def at(x: float, y: float) -> tuple[int, ...]:
        return tuple(int(v) for v in out[round(y), round(x)])

    # nose, neck, right shoulder / elbow / wrist, left arm, right hip / knee / ankle, left leg, eyes, ears
    neck = (200, 100)
    joints = [xy[0, 0], neck, *xy[0, [6, 8, 10, 5, 7, 9, 12, 14, 16, 11, 13, 15, 2, 1, 4, 3]]]
    colours = [(255, 0, 0), (255, 85, 0), (255, 170, 0), (255, 255, 0), (170, 255, 0), (85, 255, 0), (0, 255, 0),
               (0, 255, 85), (0, 255, 170), (0, 255, 255), (0, 170, 255), (0, 85, 255), (0, 0, 255), (85, 0, 255),
               (170, 0, 255), (255, 0, 255), (255, 0, 170), (255, 0, 85)]  # fmt: skip
    for p, colour in zip(joints, colours, strict=True):
        assert at(*p) == colour
        assert at(p[0], p[1] + 3) == colour  # a dot of radius 4
    limbs = [(2, 3), (2, 6), (3, 4), (4, 5), (6, 7), (7, 8), (2, 9), (9, 10), (10, 11), (2, 12), (12, 13), (13, 14)]
    for (a, b), colour in zip(limbs, colours, strict=False):
        mid = [(joints[a - 1][k] + joints[b - 1][k]) / 2 for k in (0, 1)]
        assert at(*mid) == tuple(int(v * 0.6) for v in colour), (a, b)
    assert at(200, 60) == (255, 255, 255)  # face: white
    assert at(330, 260) == at(370, 260) == (0, 0, 255)  # hand joints: blue
    assert at(350, 260) == (255, 0, 0)  # the first hand edge: hue 0


def test_controlnet_aux_helpers_take_grey_alpha_and_tiny_resolution():
    la = Image.new("LA", (20, 10), (100, 255))
    out = ca._hwc3(la)
    assert out.shape == (10, 20, 3)
    assert (out == 100).all()
    assert ca._hwc3(np.zeros((4, 4, 2), np.uint8)).min() == 255  # fully transparent -> white
    assert ca._target_size(100, 200, 8) == (64, 64)


def test_rembg_session_enlarges_tiny_images():
    seen = []

    class _S(rb.BaseSession):
        def __init__(self):
            self.inner_session = lambda im: (
                seen.append(im.size) or type("R", (), {"alpha": torch.ones(im.height, im.width)})()
            )

    (m,) = _S().predict(Image.new("RGB", (5, 7)))
    assert m.size == (5, 7)
    assert min(seen[0]) >= 32
