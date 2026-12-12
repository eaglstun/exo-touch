"""Share ComfyUI's Wan 2.1 DiT with an iPad running exo touch (SPIKE_MODE=wansplit, Sources/WanSplit.swift).

Every forward's tokens are split: this Mac keeps [0, n), the iPad runs [n, tokens) through all the blocks.
In each block both sides compute their tokens' RoPE'd keys and values, swap them, and attend over all of
them; the rest of a block is per token. The blocks here run ComfyUI's own submodules, so LoRA and other
weight patches apply; the iPad gets the patched weights once, at setup.

Frames both ways (SplitStage's): little-endian u32 header length, a JSON header
``{"op", "layer", "meta", "arrays": [{"name", "shape", "dtype"}]}``, then the arrays' bytes in order.
"""
import json
import logging
import math
import queue
import socket
import struct
import threading
import time

import torch

import comfy.model_management
import comfy.ops
import comfy.patcher_extension
from comfy.ldm.flux.math import apply_rope1
from comfy.ldm.modules.attention import AttentionTensorContainer, optimized_attention
from comfy.ldm.wan.model import WanModel, WanT2VCrossAttention
from comfy_api.latest import io

DTYPES = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32", torch.int8: "int8"}
TORCH_DTYPES = {name: dtype for dtype, name in DTYPES.items()}
STEP = 128  # the split moves in steps of this many tokens: each new share compiles new graphs on the iPad


def quantize(x):
    """8-bit K/V for the wire: each token and head as int8 with one FP32 scale (absmax / 127)."""
    xf = x.float()
    scale = xf.abs().amax(-1, keepdim=True).clamp_min(1e-12) / 127
    return torch.round(xf / scale).to(torch.int8), scale


def encode(op, layer=0, meta=None, arrays=()):
    """One frame, as the buffers to send in order; ``arrays`` is a sequence of (name, tensor)."""
    specs = [{"name": name, "shape": list(t.shape), "dtype": DTYPES[t.dtype]} for name, t in arrays]
    header = json.dumps({"op": op, "layer": layer, "meta": meta or {}, "arrays": specs}).encode()
    buffers = [struct.pack("<I", len(header)) + header]
    for _, t in arrays:
        t = t.detach().contiguous().cpu()
        buffers.append(memoryview((t.view(torch.int16) if t.dtype == torch.bfloat16 else t).numpy()).cast("B"))
    return buffers


class Link:
    """The socket; a sender thread writes frames, so both sides can send at once."""

    def __init__(self, host, port):
        self.sock = socket.create_connection((host, port), timeout=5)
        self.sock.settimeout(600)  # the weights at setup, or a whole forward, can take a while
        self.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self.outbox = queue.Queue()
        threading.Thread(target=self._send_loop, daemon=True).start()

    def _send_loop(self):
        while (buffers := self.outbox.get()) is not None:
            try:
                for buffer in buffers:
                    self.sock.sendall(buffer)
            except OSError:
                return  # the reader sees the closed socket and raises

    def send(self, buffers):
        self.outbox.put(buffers)

    def _exactly(self, count):
        buffer = bytearray(count)
        view, received = memoryview(buffer), 0
        while received < count:
            n = self.sock.recv_into(view[received:], count - received)
            if n == 0:
                raise ConnectionError("the iPad closed the connection")
            received += n
        return buffer

    def read(self, op, layer, device):
        (length,) = struct.unpack("<I", self._exactly(4))
        header = json.loads(self._exactly(length))
        if header["op"] == "error":
            raise RuntimeError(f"iPad: {header['meta'].get('message')}")
        if header["op"] != op or header["layer"] != layer:
            raise RuntimeError(f"expected {op} {layer} from the iPad, got {header['op']} {header['layer']}")
        arrays = {}
        for spec in header["arrays"]:
            dtype = TORCH_DTYPES[spec["dtype"]]
            raw = self._exactly(math.prod(spec["shape"]) * dtype.itemsize)
            arrays[spec["name"]] = torch.frombuffer(raw, dtype=dtype).view(spec["shape"]).to(device)
        return header["meta"], arrays

    def close(self):
        self.outbox.put(None)
        self.sock.close()


class WanIPadSplitPatch:
    """The connection, the split and one forward's bookkeeping, shared by every block's replace."""

    def __init__(self, blocks, host, port, share, adaptive, kv8):
        self.blocks, self.host, self.port, self.adaptive, self.kv8 = blocks, host, port, adaptive, kv8
        self.share = share  # the iPad's fraction of the tokens
        self.link = None
        self.patches_uuid = None  # the weight patches on the model being sampled
        self.sent_uuid = None  # ... and on the weights the iPad holds
        self.n = 0  # this forward: the Mac's tokens [0, n)

    def prepare(self, model_patcher):
        self.patches_uuid = model_patcher.patches_uuid

    def close(self):
        if self.link is not None:
            self.link.close()
        self.link = self.sent_uuid = None

    def _setup(self, x):
        """Connect and send every block's weights, as the blocks here would use them on ``x``."""
        if self.link is not None and self.sent_uuid == self.patches_uuid:
            return
        self.close()
        self.link = Link(self.host, self.port)
        b0 = self.blocks[0]
        meta = {"heads": b0.num_heads, "layers": len(self.blocks), "eps": b0.norm1.eps,
                "attn_eps": b0.self_attn.norm_q.eps, "cross_eps": b0.cross_attn.norm_q.eps, "norm3_eps": b0.norm3.eps}
        self.link.send(encode("setup", meta=meta))
        sample = x[:1, :1]
        for i, block in enumerate(self.blocks):
            a, c = block.self_attn, block.cross_attn
            arrays = [("modulation", comfy.model_management.cast_to(block.modulation, dtype=x.dtype, device=x.device))]
            for name, module in (("q", a.q), ("k", a.k), ("v", a.v), ("o", a.o), ("norm3", block.norm3),
                                 ("cq", c.q), ("ck", c.k), ("cv", c.v), ("co", c.o),
                                 ("up", block.ffn[0]), ("down", block.ffn[2])):
                weight, bias = comfy.ops.cast_bias_weight(module, sample)
                arrays += [(name + "_w", weight), (name + "_b", bias)]
            for name, module in (("norm_q", a.norm_q), ("norm_k", a.norm_k),
                                 ("cross_norm_q", c.norm_q), ("cross_norm_k", c.norm_k)):
                arrays.append((name, comfy.ops.cast_bias_weight(module, sample)[0]))
            self.link.send(encode("layer", layer=i, arrays=arrays))
        meta, _ = self.link.read("ready", 0, x.device)
        self.sent_uuid = self.patches_uuid
        logging.info(f"Wan iPad Split: {len(self.blocks)} blocks on the iPad at {self.host}:{self.port}, "
                     f"footprint {meta.get('footprint', 0) / 1e9:.1f} GB")

    def _begin(self, x, e0, context, pe):
        self._setup(x)
        tokens = x.shape[1]
        ipad = round(tokens * self.share / STEP) * STEP
        self.n = tokens - min(max(ipad, tokens // 5), tokens - tokens // 5)
        per_token = e0.shape[1] > 1  # time embeddings per token (Wan 2.2): each side gets its own rows
        self.link.send(encode("pass", meta={"start": self.n, "kv_bits": 8 if self.kv8 else 16}, arrays=[
            ("value", x[:, self.n:]), ("time_e0", e0[:, self.n:] if per_token else e0),
            ("context", context), ("rope", pe[:, self.n:])]))
        self.began, self.waited = time.perf_counter(), 0.0

    def _read(self, op, layer, device):
        start = time.perf_counter()
        try:
            return self.link.read(op, layer, device)
        finally:
            self.waited += time.perf_counter() - start

    def _block(self, i, x, e0, context, freqs, transformer_options):
        """WanAttentionBlock.forward for this Mac's tokens, attending over the iPad's keys and values too."""
        block = self.blocks[i]
        a = block.self_attn
        b, s, heads, d = x.shape[0], x.shape[1], a.num_heads, a.head_dim
        e = (comfy.model_management.cast_to(block.modulation, dtype=x.dtype, device=x.device).unsqueeze(0) + e0).unbind(2)
        h = torch.addcmul(e[0], block.norm1(x), 1 + e[1])
        q = apply_rope1(a.norm_q(a.q(h)).view(b, s, heads, d), freqs)
        k = apply_rope1(a.norm_k(a.k(h)).view(b, s, heads, d), freqs)
        v = a.v(h).view(b, s, heads, d)
        if self.kv8:
            (kq, ks), (vq, vs) = quantize(k), quantize(v)
            self.link.send(encode("kv", layer=i, arrays=[("k", kq), ("k_scale", ks), ("v", vq), ("v_scale", vs)]))
        else:
            self.link.send(encode("kv", layer=i, arrays=[("k", k), ("v", v)]))
        _, theirs = self._read("kv", i, x.device)
        if "k_scale" in theirs:
            theirs = {"k": (theirs["k"].float() * theirs["k_scale"]).to(k.dtype),
                      "v": (theirs["v"].float() * theirs["v_scale"]).to(v.dtype)}
        y = optimized_attention(AttentionTensorContainer(q.view(b, s, -1)),
                                AttentionTensorContainer(torch.cat([k, theirs["k"]], 1).view(b, -1, heads * d)),
                                AttentionTensorContainer(torch.cat([v, theirs["v"]], 1).view(b, -1, heads * d)),
                                heads=heads, preferred_attention=a.comfy_attention, transformer_options=transformer_options)
        x = torch.addcmul(x, a.o(y), e[2])
        x = x + block.cross_attn(block.norm3(x), context, transformer_options=transformer_options)
        return torch.addcmul(x, block.ffn(torch.addcmul(e[3], block.norm2(x), 1 + e[4])), e[5])

    def _end(self, x):
        meta, result = self._read("result", 0, x.device)
        if self.adaptive:  # move halfway to where both sides finish together: the iPad slows as it heats up
            tokens = x.shape[1] + result["value"].shape[1]
            mac = self.n / max(time.perf_counter() - self.began - self.waited, 1e-3)
            ipad = (tokens - self.n) / max((meta["ms"] - meta["wait_ms"]) / 1000, 1e-3)
            self.share = 0.5 * self.share + 0.5 * ipad / (mac + ipad)
        return torch.cat([x, result["value"]], 1)

    def block_patch(self, i):
        last = len(self.blocks) - 1

        def patch(args, extra):
            x, e0, context, pe = args["img"], args["vec"], args["txt"], args["pe"]
            try:
                if i == 0:
                    self._begin(x, e0, context, pe)
                # Between blocks only this Mac's rows travel; the last block puts the iPad's back
                n = self.n
                x = self._block(i, x[:, :n], e0[:, :n] if e0.shape[1] > 1 else e0, context, pe[:, :n],
                                args["transformer_options"])
                return {"img": self._end(x) if i == last else x}
            except (OSError, RuntimeError):
                self.close()  # the next forward reconnects and sends the weights again
                raise
        return patch


class WanIPadSplit(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        return io.Schema(
            node_id="WanIPadSplit",
            display_name="Wan iPad Split (exo touch)",
            category="advanced/model",
            description="Runs a share of every Wan 2.1 t2v DiT forward on an iPad running exo touch "
                        "(SPIKE_MODE=wansplit), over USB-C. Put it after any LoRA loaders.",
            is_experimental=True,
            inputs=[
                io.Model.Input("model"),
                io.String.Input("host", default="", tooltip="The iPad's address (its USB link-local address)."),
                io.Int.Input("port", default=5571, min=1, max=65535),
                io.Float.Input("share", default=0.5, min=0.2, max=0.8, step=0.01,
                               tooltip="The iPad's starting fraction of the tokens."),
                io.Boolean.Input("adaptive", default=True,
                                 tooltip="Move the split after every forward to where both sides finish together."),
                io.Boolean.Input("kv8", default=True,
                                 tooltip="Send keys and values over the link as 8-bit, about half the bytes. "
                                         "Each side keeps its own exact."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, host, port, share, adaptive, kv8) -> io.NodeOutput:
        diffusion_model = model.get_model_object("diffusion_model")
        if not isinstance(diffusion_model, WanModel) or not isinstance(diffusion_model.blocks[0].cross_attn, WanT2VCrossAttention):
            raise ValueError("Wan iPad Split needs a Wan text-to-video model (t2v cross-attention)")
        patch = WanIPadSplitPatch(diffusion_model.blocks, host, port, share, adaptive, kv8)
        m = model.clone()
        m.add_callback_with_key(comfy.patcher_extension.CallbacksMP.ON_PREPARE_STATE, "wan_ipad_split",
                                lambda model_patcher, timestep, model_options: patch.prepare(model_patcher))
        for i in range(len(diffusion_model.blocks)):
            m.set_model_patch_replace(patch.block_patch(i), "dit", "double_block", i)
        return io.NodeOutput(m)
