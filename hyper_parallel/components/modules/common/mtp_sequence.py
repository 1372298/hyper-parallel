# Copyright 2026 Huawei Technologies Co., Ltd
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ============================================================================
"""Fixed-length, document-aware sequence fields for teacher-forced MTP."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import torch
import torch.distributed as dist


@dataclass(frozen=True)
class MTPSequence:
    """Describe the fixed token layout shared by all MTP depths.

    Args:
        position_ids: CP-local [B, S] rotary positions in sequence order.
        next_token_labels: Optional aligned main-LM targets [B, S]. Padding
            and targets excluded from supervision carry ignore_index.
        document_ends: Global cumulative physical document ends, without a
            leading zero. Each batch row ends a document. Defaults to one
            document per row.
        token_mask: Optional CP-local [B, S] validity mask. Padding is a suffix
            in each physical document. True marks a real conditioning token.
        cp_group: Existing CP group with contiguous, equal-sized sequence shards
            ordered by group rank. None describes a local sequence.
        ignore_index: Label used for unsupervised positions, matching the loss.
    """

    position_ids: torch.Tensor
    next_token_labels: torch.Tensor | None = None
    document_ends: Sequence[int] | None = None
    token_mask: torch.Tensor | None = None
    cp_group: dist.ProcessGroup | None = None
    ignore_index: int = -100

    def steps(
        self, input_ids: torch.Tensor, depth: int,
    ) -> Iterator[tuple[torch.Tensor, torch.Tensor | None, dict[str, object]]]:
        """Yield shifted token IDs, optional targets and decoder metadata in physical row order."""
        sequence_ids, remaining, ends = self._layout(input_ids)
        valid = torch.ones_like(input_ids, dtype=torch.bool) if self.token_mask is None else self.token_mask
        fields = [input_ids, self.position_ids, valid.long()]
        if self.next_token_labels is not None:
            labels = self.next_token_labels
            if self.token_mask is not None:
                labels = labels.masked_fill(~_shift_left(valid.long(), self.cp_group).bool(), self.ignore_index)
            fields.append(labels)
        tokens = torch.stack(fields)
        for offset in range(1, depth + 1):
            tokens = _shift_left(tokens, self.cp_group)
            # Compare to the original document end even after traversing a CP boundary.
            valid = valid & (remaining > offset) & tokens[2].bool()
            targets = None
            if self.next_token_labels is not None:
                targets = tokens[3].masked_fill(~valid | (remaining <= offset + 1), self.ignore_index)
            yield tokens[0].masked_fill(~valid, 0), targets, {
                "position_ids": tokens[1].masked_fill(~valid, 0), "token_mask": valid,
                "sequence_ids": sequence_ids, "num_sequences": len(ends), "actual_seq_len": ends,
            }

    def _layout(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...]]:
        """Resolve CP-local slots against global packed document ends."""
        self._validate_fields(input_ids)
        rank = dist.get_rank(self.cp_group) if self.cp_group is not None else 0
        size = dist.get_world_size(self.cp_group) if self.cp_group is not None else 1
        batch, length = input_ids.shape
        width = length * size
        row_ends = tuple(range(width, batch * width + 1, width))
        ends = row_ends if self.document_ends is None else tuple(self.document_ends)
        if (not ends or ends[-1] != row_ends[-1] or not set(row_ends).issubset(ends)
                or any(not isinstance(end, int) or isinstance(end, bool) or end <= start
                       for start, end in zip((0, *ends), ends))):
            raise ValueError("MTP document_ends must increase and cover every global batch row")
        row_start = torch.arange(batch, device=input_ids.device)[:, None] * width
        slots = row_start + rank * length + torch.arange(length, device=input_ids.device)
        boundaries = slots.new_tensor(ends)
        sequence_ids = torch.searchsorted(boundaries, slots, right=True)
        return sequence_ids, boundaries[sequence_ids] - slots, ends

    def _validate_fields(self, input_ids: torch.Tensor) -> None:
        """Validate physical tensor metadata before the first communication."""
        if self.position_ids is None:
            raise ValueError("Fixed-length MTP requires position_ids")
        for value, dtype in ((self.position_ids, torch.long), (self.next_token_labels, torch.long),
                             (self.token_mask, torch.bool)):
            if value is not None and (value.shape != input_ids.shape or value.dtype != dtype
                                      or value.device != input_ids.device):
                raise ValueError("MTP positions, labels and token mask must match the local input IDs")


def _shift_left(fields: torch.Tensor, group: dist.ProcessGroup | None) -> torch.Tensor:
    """Send the first metadata row left and receive the next CP shard's first row."""
    halo = fields.new_zeros(fields.shape[:-1])
    if group is not None:
        head = fields[..., 0].contiguous()
        rank, size = dist.get_rank(group), dist.get_world_size(group)
        operations = []
        if rank > 0:
            operations.append(dist.P2POp(dist.isend, head, dist.get_global_rank(group, rank - 1), group))
        if rank + 1 < size:
            operations.append(dist.P2POp(dist.irecv, halo, dist.get_global_rank(group, rank + 1), group))
        if operations:
            for request in dist.batch_isend_irecv(operations):
                request.wait()
    return torch.cat((fields[..., 1:], halo.unsqueeze(-1)), dim=-1)
