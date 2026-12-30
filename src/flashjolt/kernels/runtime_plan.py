from __future__ import annotations

from contextlib import nullcontext

import torch


def _kernel_module():
    from . import kernel

    return kernel


class PreallocatedDecodeTail:
    def __init__(self, initial_capacity: int = 32):
        self._initial_capacity = max(1, int(initial_capacity))
        self._buf_k: dict[int, torch.Tensor] = {}
        self._buf_v: dict[int, torch.Tensor] = {}
        self._len: dict[int, int] = {}
        self._version: dict[int, int] = {}

    def reserve(
        self,
        layer_idx: int,
        bsz: int,
        n_kv: int,
        capacity: int,
        head_dim: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> None:
        cap = max(self._initial_capacity, int(capacity))
        cur = self._len.get(layer_idx, 0)
        old_k = self._buf_k.get(layer_idx)
        if old_k is not None and old_k.shape[0] == bsz and old_k.shape[1] == n_kv and old_k.shape[2] >= cap:
            return
        new_k = torch.empty((bsz, n_kv, cap, head_dim), dtype=dtype, device=device)
        new_v = torch.empty((bsz, n_kv, cap, head_dim), dtype=dtype, device=device)
        if old_k is not None and cur > 0 and old_k.shape[0] == bsz:
            new_k[:, :, :cur, :].copy_(old_k[:, :, :cur, :])
            new_v[:, :, :cur, :].copy_(self._buf_v[layer_idx][:, :, :cur, :])
        self._buf_k[layer_idx] = new_k
        self._buf_v[layer_idx] = new_v
        self._version[layer_idx] = self._version.get(layer_idx, 0) + 1

    def _grow(self, layer_idx: int, key_states: torch.Tensor, min_cap: int) -> None:
        bsz, n_kv, _, head_dim = key_states.shape
        old_k = self._buf_k.get(layer_idx)
        old_cap = old_k.shape[2] if old_k is not None else 0
        cap = max(self._initial_capacity, old_cap * 2 if old_cap else self._initial_capacity)
        while cap < min_cap:
            cap *= 2
        self.reserve(layer_idx, bsz, n_kv, cap, head_dim, key_states.dtype, key_states.device)

    def append(self, layer_idx: int, key_states: torch.Tensor, value_states: torch.Tensor) -> None:
        q_len = int(key_states.shape[-2])
        cur = self._len.get(layer_idx, 0)
        end = cur + q_len
        buf_k = self._buf_k.get(layer_idx)
        if buf_k is None or buf_k.shape[2] < end or buf_k.shape[0] != key_states.shape[0]:
            self._grow(layer_idx, key_states, end)
        self._buf_k[layer_idx][:, :, cur:end, :].copy_(key_states.detach())
        self._buf_v[layer_idx][:, :, cur:end, :].copy_(value_states.detach())
        self._len[layer_idx] = end

    def append_indexed(
        self,
        layer_idx: int,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        slot_idx_dev: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        buf_k = self._buf_k[layer_idx]
        buf_v = self._buf_v[layer_idx]
        buf_k.index_copy_(2, slot_idx_dev, key_states.detach())
        buf_v.index_copy_(2, slot_idx_dev, value_states.detach())
        return buf_k, buf_v

    def set_len(self, layer_idx: int, length: int) -> None:
        self._len[layer_idx] = int(length)

    def reset_len(self) -> None:
        for k in list(self._len.keys()):
            self._len[k] = 0

    def view(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        end = self._len[layer_idx]
        return self._buf_k[layer_idx][:, :, :end, :], self._buf_v[layer_idx][:, :, :end, :]

    def buffers(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        return self._buf_k[layer_idx], self._buf_v[layer_idx]

    def seq_len(self, layer_idx: int) -> int:
        return self._len.get(layer_idx, 0)

    def stride_h(self, layer_idx: int) -> int:
        return int(self._buf_k[layer_idx].stride(1))

    def stride_h_tokens(self, layer_idx: int) -> int:
        buf = self._buf_k[layer_idx]
        return int(buf.stride(1) // buf.shape[-1])

    def stride_b(self, layer_idx: int) -> int:
        return int(self._buf_k[layer_idx].stride(0))

    def version(self, layer_idx: int) -> int:
        return self._version.get(layer_idx, 0)

    def clear(self) -> None:
        self._buf_k.clear()
        self._buf_v.clear()
        self._len.clear()
        self._version.clear()


class ZeroSyncDecodeGuards:
    def __init__(self):
        self._mask: torch.Tensor | None = None
        self._mask_version: int | None = None
        self._mask_ok: bool = True
        self._position_verified: bool = False
        self._step_position: int | None = None

    def reset(self) -> None:
        self._mask = None
        self._mask_version = None
        self._mask_ok = True
        self._position_verified = False
        self._step_position = None

    def check_mask(self, layer_idx: int, attention_mask: torch.Tensor | None) -> bool:
        if attention_mask is None:
            return True
        if isinstance(attention_mask, torch.Tensor) and attention_mask.is_inference():
            self._mask = None
            self._mask_version = None
            self._mask_ok = bool((attention_mask == 0).all())
            return self._mask_ok
        if layer_idx == 0 or attention_mask is not self._mask:
            if attention_mask is not self._mask or attention_mask._version != self._mask_version:
                self._mask_ok = bool((attention_mask == 0).all())
                self._mask = attention_mask
                self._mask_version = attention_mask._version
        return self._mask_ok

    def check_position(self, layer_idx: int, position_ids: torch.Tensor | None, expected: int) -> int:
        if layer_idx == 0:
            if not self._position_verified:
                if position_ids is None:
                    raise RuntimeError("position_ids required on first decode step")
                got = int(position_ids[0, 0])
                if got != expected:
                    raise RuntimeError(
                        f"FlashJoLT fused decode: query_position={got} from position_ids != "
                        f"cache.get_seq_length()={expected}; cropped, reordered, or left-padded caches are not supported"
                    )
                self._position_verified = True
            self._step_position = expected
        return self._step_position if self._step_position is not None else expected


class CUDAGraphDecodeRunner:
    def __init__(
        self,
        model,
        cache,
        first_tokens: torch.Tensor,
        max_steps: int,
        *,
        use_cuda_graph: bool = True,
        warmup_steps: int = 2,
    ):
        self.model = model
        self.cache = cache
        self.first_tokens = first_tokens.detach().clone()
        self.bsz = int(first_tokens.shape[0])
        self.device = first_tokens.device
        self.max_steps = max(1, int(max_steps))
        self.use_cuda_graph = bool(use_cuda_graph and self.device.type == "cuda")
        self.warmup_steps = max(1, int(warmup_steps))
        self._prefill_len = int(cache._prefill_seq_len)
        self._num_layers = int(cache._num_layers)
        self._input_ids = self.first_tokens.clone()
        self._position_ids = torch.full(
            (self.bsz, 1), self._prefill_len, dtype=torch.long, device=self.device,
        )
        self._tail_slot = torch.zeros(1, dtype=torch.long, device=self.device)
        self.step_meta = torch.tensor(
            [1, self._prefill_len], dtype=torch.int32, device=self.device,
        )
        self._static_logits: torch.Tensor | None = None
        self._graph = None
        self._stream = torch.cuda.Stream(device=self.device) if self.use_cuda_graph else None
        self._scratch_pool: dict = {}
        self._steps = 0
        self._prepared = False

    def _reserve_state(self) -> None:
        cfg = self.model.config
        n_kv = int(cfg.num_key_value_heads)
        n_q = int(cfg.num_attention_heads)
        head_dim = int(getattr(cfg, "head_dim", cfg.hidden_size // n_q))
        dtype = next(self.model.parameters()).dtype
        cap = max(self.max_steps, self.warmup_steps) + 1
        for layer_idx in range(self._num_layers):
            self.cache.reserve_decode_tail(layer_idx, self.bsz, n_kv, cap, head_dim, dtype, self.device)
        q_buf = torch.empty((self.bsz, n_q, head_dim), dtype=dtype, device=self.device)
        self.cache.enable_graph_mode(q_buf, self._tail_slot, self.step_meta)

    def reset(self, first_tokens: torch.Tensor | None = None) -> None:
        src = self.first_tokens if first_tokens is None else first_tokens
        self._input_ids.copy_(src)
        self._position_ids.fill_(self._prefill_len)
        self._tail_slot.zero_()
        self.step_meta[0] = 1
        self.step_meta[1] = self._prefill_len
        self.cache.reset_decode_tail_len()
        self._steps = 0

    def _flag_stream(self):
        return torch.cuda.stream(self._stream) if self._stream is not None else nullcontext()

    def clear_nonfinite(self) -> None:
        with self._flag_stream():
            _kernel_module().clear_nonfinite(self.device)

    def raise_if_nonfinite(self) -> None:
        with self._flag_stream():
            _kernel_module().raise_if_nonfinite(self.device)

    def _body(self) -> None:
        from flashjolt.kernels import twopass as _twopass

        with _twopass.use_scratch_pool(self._scratch_pool):
            out = self.model(
                input_ids=self._input_ids,
                attention_mask=None,
                position_ids=self._position_ids,
                past_key_values=self.cache,
                use_cache=True,
                logits_to_keep=1,
            )
        last_logits = out.logits[:, -1, :]
        if self._static_logits is None:
            self._static_logits = last_logits.clone()
        else:
            self._static_logits.copy_(last_logits)
        self._input_ids.copy_(last_logits.argmax(dim=-1, keepdim=True))
        self._position_ids.add_(1)
        self._tail_slot.add_(1)
        self.step_meta.add_(1)

    def prepare(self) -> None:
        self._reserve_state()
        self.reset()
        if not self.use_cuda_graph:
            self._prepared = True
            return
        stream = self._stream
        stream.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(stream):
            _kernel_module().clear_nonfinite(self.device)
            for _ in range(self.warmup_steps):
                self._body()
        torch.cuda.current_stream(self.device).wait_stream(stream)
        torch.cuda.synchronize(self.device)
        self.raise_if_nonfinite()
        self.reset()
        self._graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._graph, stream=stream):
            self._body()
        self._prepared = True

    def step(self) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._prepared:
            self.prepare()
        if self._steps >= self.max_steps:
            raise RuntimeError(f"CUDAGraphDecodeRunner reserved {self.max_steps} decode steps; call reset() first")
        self._steps += 1
        if self._graph is not None:
            self._graph.replay()
        else:
            self._body()
        return self._static_logits, self._input_ids

    def close(self) -> None:
        self._graph = None
        self._stream = None
        self._static_logits = None
        self._scratch_pool.clear()
        self._prepared = False
        if hasattr(self.cache, "disable_graph_mode"):
            self.cache.disable_graph_mode()
