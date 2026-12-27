"""Frame-zero prompts and forward propagation using SAM 3.1 Object Multiplex."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch
import torch.nn.functional as F

from fastforks._core.upload import device_tensor
from fastforks.shared.sam2.net.position_encoding import compute_axial_cis

from .net.multiplex import HEADS, SLOTS, MultiplexTrackerModel, non_overlap
from .net.sam3 import grid_position_encoding
from .net.tracker import get_1d_sine_pe
from .params import DIM, GRID, history_frames
from .video import LOW, MAX_PTRS, NO_OBJ, NUM_MASKMEM

if TYPE_CHECKING:
    from collections.abc import Callable, Iterable, Iterator


# Bound per-frame activations independently of the object count. One mask batch
# still handles the release's 128-object benchmark without splitting the encoder.
_BUCKET_BATCH = 8
_MASK_LOGIT_PIXELS = 16 << 20  # 64 MiB of fp32 logits, except for one oversized mask


def _join(rows: list[torch.Tensor]) -> torch.Tensor:
    return rows[0] if len(rows) == 1 else torch.cat(rows)


def _initial_features(features: list[torch.Tensor] | None) -> list[torch.Tensor]:
    if features is None:
        msg = "The first frame needs interactive features"
        raise ValueError(msg)
    return features


def _resize(x: torch.Tensor, size: tuple[int, int], *, antialias: bool = False) -> torch.Tensor:
    return F.interpolate(x.float(), size, mode="bilinear", antialias=antialias, align_corners=False)


def _sparse_supplied_logits(mask: torch.Tensor) -> torch.Tensor | None:
    """Apply the same two antialias passes only where a CPU mask can change the background."""
    planes = mask[:, 0].numpy()
    objects, height, width = planes.shape
    spans = []
    covered = 0
    for plane in planes:
        if plane[0].any() and plane[-1].any():
            start, stop = 0, height
        else:
            rows = np.flatnonzero(plane.any(axis=1))
            start, stop = (int(rows[0]), int(rows[-1]) + 1) if rows.size else (0, 0)
        covered += stop - start
        if covered > objects * height // 2:
            return None
        spans.append((start, stop))

    counts = None
    if objects > 1:
        counts = np.zeros((height, width), dtype=np.min_scalar_type(objects))
        for plane, (start, stop) in zip(planes, spans, strict=True):
            counts[start:stop] += plane[start:stop]

    # Filtering a constant still rounds at the antialias weights. Reuse the actual
    # filtered background so every logit, including empty objects, keeps its exact bits.
    row = _resize(mask.new_full((1, 1, 1, width), NO_OBJ, dtype=torch.float32), (1, LOW), antialias=True)
    background = _resize(row.expand(1, 1, height, LOW).contiguous(), (LOW, LOW), antialias=True)
    out = background.expand(objects, 1, LOW, LOW).clone()
    for obj, (y0, y1) in enumerate(spans):
        if y0 == y1:
            continue
        local = planes[obj, y0:y1]
        unique = local if counts is None else local & (counts[y0:y1] == 1)
        logits = torch.where(torch.from_numpy(unique)[None, None], -NO_OBJ, NO_OBJ)
        reduced = _resize(logits, (y1 - y0, LOW), antialias=True)
        changed = np.flatnonzero((reduced.numpy()[0, 0] != row.numpy()[0, 0]).any(axis=0))
        if changed.size:
            x0, x1 = int(changed[0]), int(changed[-1]) + 1
            column = row[..., x0:x1].expand(1, 1, height, x1 - x0).clone(memory_format=torch.contiguous_format)
            column[:, :, y0:y1] = reduced[..., x0:x1]
            out[obj : obj + 1, :, :, x0:x1] = _resize(column, (LOW, x1 - x0), antialias=True)
    return out


def supplied_mask_logits(mask: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """Frame-zero logits from supplied masks, with ambiguous overlapping pixels removed."""
    if mask.shape[-2:] != size:
        mask = _resize(mask, size, antialias=True)
    if mask.dtype != torch.bool:
        mask = mask > 0.5  # noqa: PLR2004 - upstream mask threshold
    if (
        mask.device.type == "cpu"
        and mask.numel() >= 4 << 20
        and min(size) >= LOW
        and (sparse := _sparse_supplied_logits(mask)) is not None
    ):
        return sparse
    # Public mask prompts are binary. Exactly one foreground object owns a pixel.
    unique = None
    if len(mask) > 1:
        if mask.device.type == "cpu":
            # Use the narrowest exact count for the number of input objects.
            counts = mask.numpy().sum(axis=0, dtype=np.min_scalar_type(len(mask)))
            unique = torch.from_numpy(counts == 1)
        else:
            unique = mask.sum(0, dtype=torch.float32) == 1
    # Bound the full-resolution temporary logits before antialiased downsampling.
    batch = max(1, _MASK_LOGIT_PIXELS // (size[0] * size[1]))
    rows = []
    for part in mask.split(batch):
        exclusive = part if unique is None else part & unique
        rows.append(_resize(torch.where(exclusive, -NO_OBJ, NO_OBJ), (LOW, LOW), antialias=True))
    return _join(rows)


def _temporal_positions(
    pos: torch.Tensor, time: torch.Tensor, first_age: int, pointers: torch.Tensor, frames: int
) -> torch.Tensor:
    grids = [pos + time[first_age], *(pos + time[age] for age in range(frames - 2, -1, -1))]
    return torch.cat([*grids, pointers.repeat_interleave(SLOTS, dim=0)[None]], dim=1)


class MultiplexTracker:
    """Track a fixed set of objects from frame zero, retaining the release's bounded memory windows."""

    def __init__(self, model: MultiplexTrackerModel, *, bf16_positions: bool = False) -> None:
        """Prepare spatial position encodings shared by every frame and object bucket."""
        self.project_masks: (
            Callable[[torch.Tensor, torch.nn.Conv2d], tuple[torch.Tensor, torch.Tensor] | None] | None
        ) = None
        self.pack_history: Callable[[torch.Tensor, torch.Tensor], torch.Tensor | None] | None = None
        self.mask_logits = supplied_mask_logits
        self.positions = _temporal_positions
        self.m = model
        self.attend_memory: Callable[..., torch.Tensor] = model.memory_attention
        dev = model.maskmem_tpos_enc.device
        self.pos = grid_position_encoding(GRID, GRID, dev).flatten(2).transpose(1, 2)
        self.rope = compute_axial_cis(DIM // HEADS, GRID, GRID).to(dev)
        # The release encodes both decoder grids under the same autocast as its prompt
        # and mask heads. Rounding the random Fourier projection moves near-threshold masks.
        with torch.autocast(dev.type, dtype=torch.bfloat16, enabled=bf16_positions):
            self.interactive_pe = model.interactive_sam_prompt_encoder.get_dense_pe()
            self.propagation_pe = model.image_pe_layer((GRID, GRID))[None]

    def click_levels(self, levels: list[torch.Tensor]) -> list[torch.Tensor]:
        """The interactive neck's levels of one image as `decode` takes them: the 288, 144 and 72 px maps."""
        dec = self.m.interactive_sam_mask_decoder
        image = levels[-1] + self.m.interactivity_no_mem_embed.view(1, DIM, 1, 1)
        return [dec.conv_s0(levels[0]), dec.conv_s1(levels[1]), image]

    def decode(  # noqa: PLR0913, PLR0917 - as `video.Tracker.decode`
        self,
        image: torch.Tensor,
        high_res: list[torch.Tensor],
        coords: torch.Tensor | None,
        labels: torch.Tensor | None,
        mask_in: torch.Tensor | None,
        multimask: bool,  # noqa: FBT001
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """The interactive prompt encoder and mask decoder: mask logits, predicted IoU, mask tokens, object score."""
        model = self.m
        points = None if coords is None or labels is None else (coords, labels)
        sparse, dense = model.interactive_sam_prompt_encoder(points, None, mask_in)
        return model.interactive_sam_mask_decoder(
            image_embeddings=image,
            image_pe=self.interactive_pe,
            sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense,
            multimask_output=multimask,
            repeat_image=True,
            high_res_features=high_res,
        )

    def _interactive(
        self,
        image: torch.Tensor,
        high_res: list[torch.Tensor],
        coords: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model = self.m
        low, iou, tokens, obj = self.decode(image, high_res, coords, labels, None, labels.shape[1] <= 1)
        best = iou.argmax(1)
        rows = torch.arange(len(low), device=low.device)
        low = low[rows, best][:, None].float()
        token = tokens[rows, best] if tokens.shape[1] > 1 else tokens[:, 0]
        ptr = model.interactive_obj_ptr_proj(token)
        ptr = torch.where(obj > 0, ptr, model.no_obj_ptr_linear(ptr))
        return torch.where(obj[:, :, None, None] > 0, low, NO_OBJ), ptr, obj

    def _mask_pointers(
        self, image: torch.Tensor, mask: torch.Tensor, *, supplied: bool = False
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # A supplied mask replaces all predicted logits. Only the object score and
        # first mask token from the interactive transformer contribute to the pointer.
        model = self.m
        dec = model.interactive_sam_mask_decoder
        output_tokens = torch.cat((dec.obj_score_token.weight, dec.iou_token.weight, dec.mask_tokens.weight))
        downsample = model.interactive_mask_downsample
        prepared = self.project_masks(mask, downsample) if supplied and self.project_masks is not None else None
        if prepared is None:
            if supplied:
                mask = _resize(mask, (4 * LOW, 4 * LOW), antialias=True)
            prompt = _resize(downsample(mask), (LOW, LOW), antialias=True)
            present = (mask > 0).flatten(1).any(1, keepdim=True)
        else:
            prompt, present = prepared
        coords = prompt.new_zeros(len(mask), 1, 2)
        labels = torch.full((len(mask), 1), -1, device=mask.device, dtype=torch.int32)
        sparse, dense = model.interactive_sam_prompt_encoder((coords, labels), None, prompt)
        tokens = torch.cat((output_tokens.expand(len(mask), -1, -1), sparse), dim=1)
        src = image + dense
        hs, _ = dec.transformer(src, self.interactive_pe.contiguous().expand_as(src), tokens)
        obj = dec.pred_obj_score_head(hs[:, 0])
        ptr = model.interactive_obj_ptr_proj(hs[:, 2])
        ptr = torch.where(obj > 0, ptr, model.no_obj_ptr_linear(ptr))
        return torch.where(present, ptr, model.no_obj_ptr_linear(ptr)), present.float() * 20 - 10

    def initial_points(
        self,
        initial: list[torch.Tensor],
        coords: torch.Tensor | None,
        labels: torch.Tensor | None,
        size: tuple[int, int],
        *,
        propagate: bool,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Resolve point and box prompts, updating later objects' pointers for propagation."""
        if coords is None or labels is None:
            msg = "Expected coordinates and labels for a SAM 3.1 point prompt"
            raise ValueError(msg)
        *high_res, image = self.click_levels(initial)
        rows = [
            self._interactive(image, high_res, xy, lab)
            for xy, lab in zip(coords.split(SLOTS), labels.split(SLOTS), strict=True)
        ]
        low, ptr, obj = (_join(list(column)) for column in zip(*rows, strict=True))
        # Upstream reuses each subsequent object's interactive logits as a mask prompt.
        for start in range(1, len(low), SLOTS):
            part = slice(start, start + SLOTS)
            mask = low[part]
            if propagate:
                ptr[part], obj[part] = self._mask_pointers(image, mask)
            else:
                obj[part] = (mask > 0).flatten(1).any(1, keepdim=True).float() * 20 - 10
            side = mask.shape[-1] // 4
            low[part] = _resize(_resize(mask * 20 - 10, (side, side), antialias=True), (LOW, LOW), antialias=True)
        return _resize(non_overlap(_resize(low, size)), (LOW, LOW), antialias=True), ptr, obj

    def _initial(
        self,
        initial: list[torch.Tensor],
        coords: torch.Tensor | None,
        labels: torch.Tensor | None,
        mask: torch.Tensor | None,
        size: tuple[int, int],
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if mask is None:
            return self.initial_points(initial, coords, labels, size, propagate=True)
        image = initial[-1] + self.m.interactivity_no_mem_embed.view(1, DIM, 1, 1)
        rows = [self._mask_pointers(image, batch, supplied=True) for batch in mask.split(SLOTS)]
        ptr = _join([p for p, _ in rows])
        obj = _join([o for _, o in rows])
        low = self.mask_logits(mask, size)
        return low, ptr, obj

    def _condition(  # noqa: PLR0913, PLR0917 - frame and three bounded memory banks
        self,
        image: torch.Tensor,
        t: int,
        n_frames: int,
        mem: dict[int, torch.Tensor],
        images: dict[int, torch.Tensor],
        ptrs: dict[int, torch.Tensor],
    ) -> torch.Tensor:
        model = self.m
        time_pos = model.maskmem_tpos_enc[:, 0]
        history, ptr_frames = history_frames(t, n_frames)
        pointers = len(ptr_frames) * SLOTS
        ages = device_tensor([t - k for k in ptr_frames], device=image.device)
        ptr_pos = model.obj_ptr_tpos_proj(get_1d_sine_pe(ages / (min(n_frames, MAX_PTRS) - 1), DIM))
        # The conditioning frame uses upstream's v2 temporal encoding. Subsequent
        # spatial memories are ordered oldest first and indexed by their age minus one.
        first_age = NUM_MASKMEM - t - 1 if t < NUM_MASKMEM else NUM_MASKMEM - 1
        image_hist = torch.cat([*(images[k] for k in history), images[0].new_zeros((1, pointers, DIM))], dim=1)
        pos = self.positions(self.pos, time_pos, first_age, ptr_pos, len(history))
        chunks = []
        for start in range(0, len(mem[0]), _BUCKET_BATCH):
            part = slice(start, start + _BUCKET_BATCH)
            memory = torch.cat(
                [*(mem[k][part].to(images[0].dtype) for k in history), *(ptrs[k][part] for k in ptr_frames)], dim=1
            )
            chunks.append(self.attend_memory(image, self.pos, memory, image_hist, pos, self.rope, pointers))
        return _join(chunks).transpose(1, 2).reshape(-1, DIM, GRID, GRID)

    def decoder_high_res(self, levels: list[torch.Tensor]) -> list[torch.Tensor]:
        """Project the two high-resolution propagation maps once for every group in the frame."""
        decoder = self.m.sam_mask_decoder
        return [decoder.conv_s0(levels[0]), decoder.conv_s1(levels[1])]

    def _decode(
        self,
        conditioned: torch.Tensor,
        high_res: list[torch.Tensor],
        slot_embedding: torch.Tensor,
        slots: int,
        p: int,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        model = self.m
        dec = model.sam_mask_decoder
        decoded = [
            dec(features, self.propagation_pe, high_res, embeddings, slots)
            for features, embeddings in zip(
                conditioned.split(_BUCKET_BATCH), slot_embedding.split(_BUCKET_BATCH), strict=True
            )
        ]
        low, token, obj = (_join(list(column)).flatten(0, 1)[:p] for column in zip(*decoded, strict=True))
        low = torch.where(obj[:, :, None, None] > 0, low[:, None].float(), NO_OBJ)
        ptr = model.obj_ptr_proj(token)
        ptr = torch.where(obj > 0, ptr, model.no_obj_ptr_linear(ptr))
        return low, ptr, obj

    def _slot_layout(self, p: int, *, mask_prompt: bool) -> tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]:
        # Separate add_new_points calls create singleton states upstream. A single
        # add_new_masks call packs its objects into consecutive groups of sixteen.
        slots = min(p, SLOTS) if mask_prompt else 1
        buckets = (p + slots - 1) // slots
        index = torch.arange(p, device=self.pos.device) * (1 if mask_prompt else SLOTS)
        valid = torch.zeros(buckets * SLOTS, device=self.pos.device, dtype=torch.bool)
        valid[index] = True
        valid = valid.view(buckets, SLOTS, 1)
        slot_embedding = torch.where(valid, self.m.output_valid_embed, self.m.output_invalid_embed)

        return slots, index, valid, slot_embedding

    def _history_tensors(
        self, encoded: torch.Tensor, absent: torch.Tensor, image: torch.Tensor, ptr: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bias = (absent.to(encoded.dtype) * self.m.no_obj_embed_spatial).sum(1)
        precast = self.m.memory_attention.precast_bf16
        memory = (
            self.pack_history(encoded, bias) if precast and self.pack_history and image.dtype == torch.float16 else None
        )
        if memory is None:
            memory = (encoded + bias[..., None, None]).bfloat16().flatten(2).transpose(1, 2)
            if precast:
                memory = memory.to(image.dtype).bfloat16().contiguous()
        if precast:
            image = image.bfloat16().contiguous()
            ptr = ptr.bfloat16()
        return memory, image, ptr

    def run(  # noqa: PLR0913 - frame source and the alternative prompt kinds
        self,
        frames: Iterable[tuple[list[torch.Tensor] | None, list[torch.Tensor]]],
        n_frames: int,
        *,
        coords: torch.Tensor | None,
        labels: torch.Tensor | None,
        mask: torch.Tensor | None,
        size: tuple[int, int],
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
        """Use interactive features on frame zero and propagation features on every frame; `(low, score)` of each."""
        if n_frames == 1 and mask is None:
            initial, _ = next(iter(frames))
            low, _, obj = self.initial_points(_initial_features(initial), coords, labels, size, propagate=False)
            yield low, obj
            return
        model = self.m
        prompt = mask if mask is not None else coords
        if prompt is None:
            msg = "Expected a mask or coordinate prompt"
            raise ValueError(msg)
        p = len(prompt)
        slots, index, valid, slot_embedding = self._slot_layout(p, mask_prompt=mask is not None)
        buckets = len(valid)

        def pack(x: torch.Tensor) -> torch.Tensor:
            out = x.new_zeros(buckets * SLOTS, *x.shape[1:])
            out.index_copy_(0, index, x)
            return out.unflatten(0, (buckets, SLOTS))

        mem, images, ptrs = {}, {}, {}
        for t, (initial, propagation) in enumerate(frames):
            raw = propagation[-1]
            image = raw.flatten(2).transpose(1, 2)
            if t == 0:
                low, ptr, obj = self._initial(_initial_features(initial), coords, labels, mask, size)
            else:
                conditioned = self._condition(image, t, n_frames, mem, images, ptrs)
                low, ptr, obj = self._decode(conditioned, self.decoder_high_res(propagation), slot_embedding, slots, p)
            if t + 1 < n_frames:
                if t:
                    memories = [
                        model.maskmem_backbone.from_logits(raw, batch, slots)
                        for batch in low.split(_BUCKET_BATCH * slots)
                    ]
                else:
                    memories = model.maskmem_backbone.from_initial(raw, low, slots, valid, _BUCKET_BATCH)
                encoded = _join(memories)
                absent = pack(obj) <= 0
                mem[t], images[t], ptr = self._history_tensors(encoded, absent, image, ptr)
                ptrs[t] = pack(ptr)
                if t >= NUM_MASKMEM:
                    del mem[t - NUM_MASKMEM + 1], images[t - NUM_MASKMEM + 1]
                if t >= MAX_PTRS:
                    del ptrs[t - MAX_PTRS + 1]
            yield low, obj
