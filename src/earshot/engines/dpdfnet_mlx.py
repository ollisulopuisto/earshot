"""DPDFNet-8 on the GPU of an Apple Mac: the same network and weights, a layer at a time.

The ONNX file takes one frame of 10 ms and hands its state to the next, so on a GPU it was
slower than on the processor. But no layer needs what a later one made of the frame before.
So each layer here goes through the whole recording before the next one starts: the layers
that run along frequency take every frame at once, those that run along time every band at
once. Against onnxruntime the sound differed by -159 dBFS where it was at -23 (2026-12-29).

What the graph keeps in its state is a delay here: ``_past`` puts silent frames before the
first, as the empty state does. The names of the weights are those in the pinned file.
"""

from __future__ import annotations

import threading
from pathlib import Path

import numpy as np

from .. import memory
from .mlx_gpu import mlx

BINS, LOW = 481, 96  # of the spectrum, and those that the deep filter makes
BLOCKS, WIDTH = 8, 64
TAPS, AHEAD = 5, 2  # frames the deep filter reads, and how many it holds back
KEEP = 0.98  # of the running level that the input is measured against
SCALE = 960
# Frames at a time in the layers with a value for every bin, which look two frames back at
# most. All of ten seconds at once took 2 GB.
PIECE = 128

# The step of a gated recurrent layer for many rows at once, forwards or, for the second
# set of weights, backwards. What the input adds is multiplied out before, by MLX. A thread
# for each unit, and ROWS rows to a threadgroup: a row by itself reads all the weights from
# memory at every step, and that was 50 times slower than the arithmetic.
ROWS = 8
_GRU = """
    constexpr uint R = 8;
    uint H = size[0], T = size[1], D = size[2], all = size[3];
    uint u = thread_position_in_threadgroup.x, group = threadgroup_position_in_grid.x;
    uint d = group % D, first = group / D * R, many = min(R, all - first);
    threadgroup float4 state[R * 64]  /* 256 units */;
    threadgroup float* h = (threadgroup float*)state;
    for (uint r = 0; r < many; r++) h[r * H + u] = before[((first + r) * D + d) * H + u];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device float4* v = (const device float4*)(from_state + d * 3 * H * H);
    float3 kept = float3(state_bias[d * 3 * H + u], state_bias[(d * 3 + 1) * H + u],
                         state_bias[(d * 3 + 2) * H + u]);
    for (uint step = 0; step < T; step++) {
        uint t = d == 1 ? T - 1 - step : step;
        float3 b[R];
        for (uint r = 0; r < many; r++) b[r] = kept;
        for (uint i = 0; i < H / 4; i++) {
            float4 v0 = v[u * H / 4 + i], v1 = v[(H + u) * H / 4 + i];
            float4 v2 = v[(2 * H + u) * H / 4 + i];
            for (uint r = 0; r < many; r++) {
                float4 z = state[r * H / 4 + i];
                b[r] += float3(dot(v0, z), dot(v1, z), dot(v2, z));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0; r < many; r++) {
            const device float* a = given + (((first + r) * T + t) * D + d) * 3 * H + u;
            float reset = 1 / (1 + exp(-a[0] - b[r].x)), stay = 1 / (1 + exp(-a[H] - b[r].y));
            float fresh = tanh(a[2 * H] + reset * b[r].z);
            float next = (h[r * H + u] - fresh) * stay + fresh;
            h[r * H + u] = next;
            out[(((first + r) * T + t) * D + d) * H + u] = next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
"""
# Steps in one go. The system ends what keeps the GPU too long, and then everything fails.
STEPS = 256


def _fields(data: memoryview):
    """(number, value) of each field of a protobuf message."""
    at = 0

    def number() -> int:
        nonlocal at
        value = shift = 0
        while True:
            byte = data[at]
            at += 1
            value |= (byte & 127) << shift
            shift += 7
            if byte < 128:
                return value

    while at < len(data):
        key = number()
        if key & 7 == 0:
            yield key >> 3, number()
            continue
        length = {1: 8, 5: 4}.get(key & 7) or number()
        yield key >> 3, data[at : at + length]
        at += length


def _tensor(message: memoryview) -> tuple[str, np.ndarray | None]:
    """The name and values of a tensor, None if it is not of 32-bit floats."""
    shape, kind, name, raw = [], 0, "", None
    for field, value in _fields(message):
        if field == 1:
            if isinstance(value, int):
                shape.append(value)
            else:  # packed: a list of numbers without their keys
                shape += [int(n) for n in _packed(value)]
        elif field == 2:
            kind = value
        elif field == 8:
            name = bytes(value).decode()
        elif field in (4, 9):
            raw = bytes(value)
    if kind != 1 or raw is None:
        return name, None
    return name, np.frombuffer(raw, "<f4").reshape(shape)


def _packed(data: memoryview):
    value = shift = 0
    for byte in data:
        value |= (byte & 127) << shift
        shift += 7
        if byte < 128:
            yield value
            value = shift = 0


def read(path: Path) -> tuple[dict[str, np.ndarray], dict[str, list[str]]]:
    """The weights in an ONNX file, and for each output of the graph what it is made from."""
    weights, made_from = {}, {}
    model = memoryview(Path(path).read_bytes())
    graph = next(value for field, value in _fields(model) if field == 7)
    for field, message in _fields(graph):
        if field == 5:
            name, values = _tensor(message)
            if values is not None:
                weights[name] = values
        elif field == 1:
            node = [(f, v) for f, v in _fields(message) if f in (1, 2, 5)]
            output = next(bytes(v).decode() for f, v in node if f == 2)
            made_from[output] = [bytes(v).decode() for f, v in node if f == 1]
            if not made_from[output]:  # a constant
                for f, attribute in node:
                    for g, tensor in _fields(attribute) if f == 5 else ():
                        if g == 5 and (values := _tensor(tensor)[1]) is not None:
                            weights[output] = values
    return weights, made_from


class _Waiting:
    def __init__(self, given: np.ndarray):
        self.given, self.answer, self.failed = given, None, None


class Together:
    """Runs one batch at a time. Whoever gets the turn takes along the others that wait with
    as much to do, ``most`` in all, and each of them finds its answer ready."""

    def __init__(self, run, most: int = 4):
        self.run, self.most, self.waiting = run, most, []
        self._turn, self._list = threading.Lock(), threading.Lock()

    def __call__(self, given: np.ndarray) -> np.ndarray:
        mine = _Waiting(given)
        with self._list:
            self.waiting.append(mine)
        with self._turn:
            if mine.answer is None and mine.failed is None:
                self._serve(mine)
        if mine.failed is not None:
            raise RuntimeError(str(mine.failed)) from mine.failed
        return mine.answer

    def _serve(self, mine: _Waiting) -> None:
        with self._list:
            others = [one for one in self.waiting
                      if one is not mine and one.given.shape == mine.given.shape]
            batch = [mine, *others[: self.most - 1]]
            self.waiting = [one for one in self.waiting if one not in batch]
        try:
            for one, answer in zip(batch, self.run(np.stack([one.given for one in batch]))):
                one.answer = answer
        except Exception as exc:  # noqa: BLE001 - for each of them to raise in its own thread
            for one in batch:
                one.failed = exc


class Network:
    def __init__(self, path: Path, start: np.ndarray):
        mx = self.mx = mlx()
        weights, made_from = read(path)
        self.level, self.power = start[:BINS].astype(float), start[BINS : BINS + LOW].astype(float)
        self.spread = weights[made_from["/model/erb_norm/Div_output_0"][1]]
        self.across = {}
        for path_ in ("dprnn_erb", "dprnn_df"):
            for n in range(BLOCKS):
                at = f"/model/enc/{path_}/blocks.{n}"
                w, r, b = (weights[name] for name in
                           made_from[f"{at}/intra_gru/GRU_output_0"][1:4])
                # ONNX has the gates as update, reset, new; a GRU cell has reset first.
                gates = [i * WIDTH + j for i in (1, 0, 2) for j in range(WIDTH)]
                self.across[path_, n] = [mx.array(a) for a in (
                    w[:, gates], r[:, gates], b[:, gates], b[:, [3 * WIDTH + g for g in gates]],
                    weights[made_from[f"{at}/fc_intra/MatMul_output_0"][1]])]
        self.last_bias = float(weights[made_from[
            "/model/erb_dec/conv0_out/conv0_out.0/Conv_output_0"][2]].item())
        self.w = {name: mx.array(values) for name, values in weights.items()}
        mx.eval(self.w, self.across)  # now: another thread may be the first to use them
        self.gru = mx.fast.metal_kernel(
            name="earshot_gru", output_names=["out"], source=_GRU,
            input_names=["given", "from_state", "state_bias", "before", "size"])
        # One stretch leaves most of the GPU idle: four took it 1.4 times as long.
        # That peaked at 1.9 GB instead of 1.3, choosing for a 56-minute call.
        self.together = Together(self._batch, most=1 if memory.is_small() else 4)

    def _recur(self, x, w, r, b, c):
        """``x`` is (rows, steps, inputs); a second set of weights reads it backwards."""
        mx = self.mx
        (rows, steps, _), both, units = x.shape, len(w), r.shape[-1]
        given = mx.stack([x @ w[d].T + b[d] for d in range(both)], 2)
        state, made = mx.zeros((rows, both, units)), []
        # Backwards needs the end first, and there it is only the 40 or 48 bands.
        length = steps if both == 2 else STEPS
        for at in range(0, steps, length):
            some = given[:, at : at + length]
            made.append(self.gru(
                inputs=[mx.contiguous(some), r, c, mx.contiguous(state),
                        mx.array([units, some.shape[1], both, rows], dtype=mx.uint32)],
                grid=(-(-rows // ROWS) * both * units, 1, 1), threadgroup=(units, 1, 1),
                output_shapes=[(rows, some.shape[1], both, units)],
                output_dtypes=[mx.float32])[0])
            state = made[-1][:, -1]
            mx.eval(state)
        return mx.concatenate(made, 1).reshape(rows, steps, both * units)

    def _in_time(self, x, name):
        return self._recur(x, *(self.w[f"{name}.grucell.{part}"][None] for part in
                                ("weight_ih", "weight_hh", "bias_ih", "bias_hh")))

    def _conv(self, x, name, stride=1, pad=(0, 1)):
        w = self.w[name].transpose(0, 2, 3, 1)
        return self.mx.conv2d(x, w, stride=(1, stride), padding=pad,
                              groups=x.shape[-1] // w.shape[-1])

    def _point(self, x, number):
        """A 1 x 1 convolution, its bias and a ReLU."""
        return self._over(self._conv(x, f"onnx::Conv_{number}", pad=(0, 0))
                          + self.w[f"onnx::Conv_{number + 1}"])

    def _over(self, x):
        return self.mx.maximum(x, 0)

    def _grouped(self, x, name):
        w = self.w[f"{name}.weight"]
        groups, inputs, outputs = w.shape
        lead = x.shape[:-1]
        return ((x.reshape(*lead, groups, 1, inputs) @ w).reshape(*lead, groups * outputs)
                + self.w[f"{name}.bias"])

    def _norm(self, x, name):
        return self.mx.fast.layer_norm(x, self.w[f"{name}.weight"], self.w[f"{name}.bias"], 1e-5)

    def _past(self, x, frames):
        return self.mx.pad(x, [(0, 0), (frames, 0)] + [(0, 0)] * (x.ndim - 2))

    def _later(self, x, frames):
        return self._past(x, frames)[:, : x.shape[1]]

    def _dual_path(self, x, path):
        mx = self.mx
        many, frames, bands, width = x.shape
        for n in range(BLOCKS):
            name = f"model.enc.{path}.blocks.{n}"
            *gru, mix = self.across[path, n]
            y = self._recur(x.reshape(many * frames, bands, width), *gru)
            y = self._norm(y @ mix + self.w[f"{name}.fc_intra.bias"], f"{name}.ln_intra")
            x = x + y.reshape(x.shape)
            y = x.transpose(0, 2, 1, 3).reshape(many * bands, frames, width)
            y = self._in_time(y, f"{name}.inter_gru")
            y = y @ self.w[f"{name}.fc_inter.weight"].T + self.w[f"{name}.fc_inter.bias"]
            y = self._norm(y, f"{name}.ln_inter")
            x = x + y.reshape(many, bands, frames, width).transpose(0, 2, 1, 3)
            mx.eval(x)  # lets go of what made it
        return x

    def _measured(self, x):
        """The level of each bin and the low bins themselves, against how they usually are."""
        from scipy.signal import lfilter

        def usual(values, start):
            before = np.broadcast_to(KEEP * start, (len(values), 1, len(start)))
            return lfilter([1 - KEEP], [1, -KEEP], values.astype(float), axis=1, zi=before)[0]

        size = np.sqrt((x**2).sum(-1))
        level = 10 * np.log10(size + 1e-10)
        level = (level - usual(level, self.level)) / self.spread
        power = usual(size[:, :, :LOW], self.power)
        return level[:, :, :-1, None], x[:, :, :LOW] / np.sqrt(power + 1e-12)[..., None]

    def __call__(self, spectrum: np.ndarray) -> np.ndarray:
        """What the graph returns for each frame, for ``(frames, bins)``."""
        return self.together(spectrum)

    def _batch(self, spectrum: np.ndarray) -> np.ndarray:
        x = (np.stack([spectrum.real, spectrum.imag], -1) / SCALE).astype(np.float32)
        level, low = self._measured(x)
        y = self._run(*(self.mx.array(np.asarray(a, dtype=np.float32)) for a in (x, level, low)))
        return y[..., 0] + 1j * y[..., 1]

    def _run(self, x, level, low) -> np.ndarray:
        mx, over = self.mx, self._over
        many, frames = x.shape[:2]

        # Encoder: the levels, the low bins, and one summary of both.
        enc = "model.enc"
        heard = self._past(level, 2)
        piece = PIECE // many
        pieces = [(at, min(frames, at + piece)) for at in range(0, frames, piece)]

        def finest(start, stop):
            return over(self._conv(heard[:, start : stop + 2], "onnx::Conv_5114")
                        + self.w["onnx::Conv_5115"])

        made = []
        for piece in pieces:
            made.append(self._point(self._conv(finest(*piece), f"{enc}.erb_conv1.0.weight", 3), 5117))
            mx.eval(made[-1])
        e1 = mx.concatenate(made, 1)
        e2 = self._point(self._conv(e1, f"{enc}.erb_conv2.0.weight", 2), 5120)
        e3 = self._point(self._conv(e2, f"{enc}.erb_conv3.0.weight", 2), 5123)
        before = self._past(low, 2)
        d0 = self._point(mx.concatenate([
            self._conv(before[..., i : i + 1], f"{enc}.df_conv0.1.convs.{i}.weight")
            for i in (0, 1)], -1), 5126)
        d1 = self._point(self._conv(d0, f"{enc}.df_conv1.0.weight", 2), 5129)
        both = [over(self._grouped(self._dual_path(of, path).reshape(many, frames, -1), into))
                for of, path, into in ((e3, "dprnn_erb", f"{enc}.erb_fc_emb.0"),
                                       (d1, "dprnn_df", f"{enc}.df_fc_emb.0"))]
        y = over(self._grouped(mx.concatenate(both, -1), f"{enc}.emb_gru.linear_in.0"))
        summary = over(self._grouped(self._in_time(y, f"{enc}.emb_gru.gru.0"),
                                     f"{enc}.emb_gru.linear_out.0"))

        # A gain for every bin.
        dec = "model.erb_dec"
        y = over(self._grouped(summary, f"{dec}.emb_gru.linear_in.0"))
        for n in (0, 1):
            y = self._in_time(y, f"{dec}.emb_gru.gru.{n}")
        y = over(self._grouped(y, f"{dec}.emb_gru.linear_out.0"))
        y = over(self._grouped(y, f"{dec}.erb_fc_emb.0")).reshape(many, frames, -1, WIDTH)
        made = []
        for start, stop in pieces:
            z = y[:, start:stop]
            for skipped, own, name, parts, out in ((e3, 5132, "convt3", 2, 5135),
                                                   (e2, 5138, "convt2", 2, 5141),
                                                   (e1, 5144, "convt1", 3, 5147)):
                z = self._point(skipped[:, start:stop], own) + z
                z = mx.stack([self._conv(z, f"{dec}.{name}.0.convs.{i}.weight")
                              for i in range(parts)], 3).reshape(many, stop - start, -1, WIDTH)
                z = self._point(z, out)
            z = self._conv(self._point(finest(start, stop), 5150) + z, "onnx::Conv_5153")
            made.append(mx.sigmoid(z + self.last_bias)[..., 0])
            mx.eval(made[-1])
        gain = mx.concatenate(made, 1)
        gain = mx.concatenate([gain, gain[..., -2:-1]], -1)

        # A filter over five frames for each low bin.
        dec = "model.df_dec"
        y = over(self._grouped(summary, f"{dec}.df_gru.linear_in.0"))
        for n in (0, 1):
            y = self._in_time(y, f"{dec}.df_gru.gru.{n}")
        y = mx.tanh(self._grouped(y + self._grouped(summary, f"{dec}.df_skip"), f"{dec}.df_out.0"))
        before = self._past(d0, 4)
        direct = self._point(mx.concatenate([
            self._conv(before[..., i * 32 : i * 32 + 32], f"{dec}.df_convp.1.convs.{i}.weight",
                       pad=(0, 0)) for i in (0, 1)], -1), 5156)
        taps = (y.reshape(many, frames, LOW, 2 * TAPS) + direct).reshape(many, frames, LOW, TAPS, 2)
        taps = self._later(taps, AHEAD)

        quieter = self._later(x, AHEAD) * gain[..., None]
        before = self._past(quieter[:, :, :LOW], TAPS - 1)
        seen = mx.stack([before[:, i : i + frames] for i in range(TAPS)], 3)
        real = (seen[..., 0] * taps[..., 0] - seen[..., 1] * taps[..., 1]).sum(3)
        imag = (seen[..., 0] * taps[..., 1] + seen[..., 1] * taps[..., 0]).sum(3)
        out = mx.concatenate([mx.stack([real, imag], -1),
                              self._later(quieter, AHEAD)[:, :, LOW:]], 2) * SCALE
        mx.eval(out)
        return np.array(out)
