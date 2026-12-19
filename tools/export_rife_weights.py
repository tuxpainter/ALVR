"""Export Practical-RIFE v4.22-lite / v4.25 / v4.25-lite / v4.26 PyTorch checkpoints (.pkl)
to a single deterministic AFXRIFE2 (.afxw) binary file for ALVR's DirectML backend.

Usage:
    python3 tools/export_rife_weights.py <flownet_v4.26.pkl> <out.afxw> [--model 4.26] [--any-source]

Pure Python 3 standard library (no torch, no numpy).
Folds ResConv's static per-channel `beta` into each conv's weights and biases in FP32
before rounding to FP16, and rewrites Head.cnn3 and IFBlock.lastconv (+ PixelShuffle(2))
into equivalent stride-1 3x3 forward convolutions for fast NHWC FP16 WMMA execution.

Header layout (176 bytes, little-endian):
    magic[8]        = b"AFXRIFE2"
    version         = 300
    model           = 426 (or 425, 4251, 4221)
    blocks          = 5 (or 4 for 4.22-lite)
    convblock       = 8
    headMidC        = 16
    headOutC        = 4
    alignPx         = max(scale) * 4  (64 for 4.26/4.25, 128 for 4.25-lite, 32 for 4.22-lite)
    flags           = 3 (bit 0: ResConv residuals, bit 1: final block 5-ch compact lastconv)
    c[6]            = per-block channels (padded with 0)
    inPad[6]        = per-block padded input channels (16, 32, 32, 32, 32, 0)
    scale[6]        = per-block scales (16, 8, 4, 2, 1, 0)
    lastOut[6]      = per-block 3x3 lastconv output channels (208, 208, 208, 208, 80, 0)
    payload         = uint64 payload byte length (including trailing 4-byte FNV-1a checksum)
    sourceSha256    = 32-byte SHA-256 of the source .pkl checkpoint
"""
import array
import collections
import hashlib
import io
import pickle
import struct
import sys
import zipfile
from pathlib import Path

MODELS = {
    "4.26": {
        "id": 426,
        "c": [192, 128, 96, 64, 32],
        "scale": [16, 8, 4, 2, 1],
        "head_mid": 16,
        "head_out": 4,
        "sha256": "45c7f74156704769dc9f85cfcaf8552e1e926f9399dcfa3a553dee88fac6f53f",
    },
    "4.25": {
        "id": 425,
        "c": [192, 128, 96, 64, 32],
        "scale": [16, 8, 4, 2, 1],
        "head_mid": 16,
        "head_out": 4,
        "sha256": None,
    },
    "4.25.lite": {
        "id": 4251,
        "c": [192, 128, 96, 64, 24],
        "scale": [32, 16, 8, 4, 1],
        "head_mid": 16,
        "head_out": 4,
        "sha256": "81cdba223fe72a120130cc8552e5d2ecac824259d406f0c15323b3decf96b8b1",
    },
    "4.22.lite": {
        "id": 4221,
        "c": [192, 128, 64, 32],
        "scale": [8, 4, 2, 1],
        "head_mid": 16,
        "head_out": 4,
        "sha256": "8f6fb9105ba9e946762ee7190acbca3ca1cf14193eb81ca0955d492fb8558692",
    },
}

CONVBLOCK = 8
TRAINING_ONLY = ("teacher.", "caltime.", "block_tea.", "contextnet.", "unet.")


class Tensor:
    def __init__(self, storage, offset, size, stride):
        self.data, self.offset, self.shape, self.stride = storage, offset, tuple(size), tuple(stride)

    def at(self, *idx):
        return self.data[self.offset + sum(i * s for i, s in zip(idx, self.stride))]


def load_checkpoint(raw):
    z = zipfile.ZipFile(io.BytesIO(raw))
    pkl = next(n for n in z.namelist() if n.endswith("/data.pkl"))
    prefix = pkl[: -len("data.pkl")]
    storages = {}

    def rebuild(storage, offset, size, stride, *rest):
        return Tensor(storage, offset, size, stride)

    class Unpickler(pickle.Unpickler):
        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return rebuild
            if module == "torch" and name == "FloatStorage":
                return name
            raise pickle.UnpicklingError(f"unexpected {module}.{name} in checkpoint")

        def persistent_load(self, pid):
            kind, stype, key, _location, numel = pid
            if kind != "storage" or stype != "FloatStorage":
                raise pickle.UnpicklingError(f"unexpected storage {pid}")
            if key not in storages:
                a = array.array("f")
                a.frombytes(z.read(prefix + "data/" + key))
                if sys.byteorder != "little":
                    a.byteswap()
                assert len(a) == numel, (key, len(a), numel)
                storages[key] = a
            return storages[key]

    return Unpickler(io.BytesIO(z.read(pkl))).load()


def f16(values):
    return struct.pack(f"<{len(values)}e", *values)


def main():
    model_name = "4.26"
    pos_args = []
    i = 1
    while i < len(sys.argv):
        if sys.argv[i] == "--model" and i + 1 < len(sys.argv):
            model_name = sys.argv[i + 1]
            i += 2
        elif sys.argv[i].startswith("--"):
            i += 1
        else:
            pos_args.append(sys.argv[i])
            i += 1

    if len(pos_args) != 2 or model_name not in MODELS:
        sys.exit(
            f"Usage: {sys.argv[0]} <flownet.pkl> <out.afxw> [--model {'|'.join(MODELS)}]"
        )

    cfg = MODELS[model_name]
    src, out = Path(pos_args[0]), Path(pos_args[1])
    raw = src.read_bytes()
    sha = hashlib.sha256(raw).digest()

    sd = {
        (k[len("module."):] if k.startswith("module.") else k): v
        for k, v in load_checkpoint(raw).items()
    }
    used = set()

    def take(name, shape):
        assert name in sd, f"missing tensor {name}"
        t = sd[name]
        assert t.shape == tuple(shape), f"{name}: got {t.shape}, expected {shape}"
        used.add(name)
        return t

    def pack_conv(name, k, c_in, c_pad, beta_name=None, fold_identity=False):
        w = take(name + ".weight", (k, c_in, 3, 3))
        b = take(name + ".bias", (k,))
        if beta_name is not None:
            beta = take(beta_name, (1, k, 1, 1))
            scales = [beta.at(0, o, 0, 0) for o in range(k)]
        else:
            scales = [1.0] * k
        vals = [
            ((w.at(o, ci, r, s) * scales[o]) + (1.0 if (fold_identity and o == ci and r == 1 and s == 1) else 0.0))
            if ci < c_in else 0.0
            for o in range(k)
            for r in range(3)
            for s in range(3)
            for ci in range(c_pad)
        ]
        bvals = [b.at(o) * scales[o] for o in range(k)]
        return f16(vals) + f16(bvals)

    head_mid = cfg["head_mid"]
    head_out = cfg["head_out"]
    blocks = len(cfg["c"])
    c_list = cfg["c"]
    scale_list = cfg["scale"]
    in_raw = [7 + 2 * head_out] + [8 + 4 + 8 + 2 * head_out] * (blocks - 1)
    in_pad = [((x + 15) // 16) * 16 for x in in_raw]
    last_out = [16 * 13] * (blocks - 1) + [16 * 5]
    align_px = max(scale_list) * 4

    payload = bytearray()

    # 1. Head encoder: cnn0 (3->16, pad 3->4), cnn1 (16->16), cnn2 (16->16), cnn3 (T2d 16->4 -> 3x3 16->16)
    payload += pack_conv("encode.cnn0", head_mid, 3, 4)
    payload += pack_conv("encode.cnn1", head_mid, head_mid, head_mid)
    payload += pack_conv("encode.cnn2", head_mid, head_mid, head_mid)

    hwt = take("encode.cnn3.weight", (head_mid, head_out, 4, 4))
    hbt = take("encode.cnn3.bias", (head_out,))
    head_k = 4 * head_out
    hw = [0.0] * (head_k * 9 * head_mid)
    hb = [0.0] * head_k
    for py in range(2):
        for px in range(2):
            for co in range(head_out):
                o = (py * 2 + px) * head_out + co
                hb[o] = hbt.at(co)
                for dr in (py, py + 1):
                    for dc in (px, px + 1):
                        base = ((o * 3 + dr) * 3 + dc) * head_mid
                        ky, kx = 3 + py - 2 * dr, 3 + px - 2 * dc
                        for ci in range(head_mid):
                            hw[base + ci] = hwt.at(ci, co, ky, kx)
    payload += f16(hw) + f16(hb)

    # 2. IFBlocks
    for bi in range(blocks):
        c = c_list[bi]
        blk = f"block{bi}"
        payload += pack_conv(f"{blk}.conv0.0.0", c // 2, in_raw[bi], in_pad[bi])
        payload += pack_conv(f"{blk}.conv0.1.0", c, c // 2, c // 2)
        for k in range(CONVBLOCK):
            payload += pack_conv(
                f"{blk}.convblock.{k}.conv", c, c, c,
                beta_name=f"{blk}.convblock.{k}.beta",
                fold_identity=True,
            )

        # lastconv: ConvTranspose2d(c, 52, k=4, s=2, p=1) + PixelShuffle(2)
        # rewritten as 3x3 conv with 16 * num_ch outputs (num_ch=13 for blocks 0..N-2, 5 for final block)
        wt = take(f"{blk}.lastconv.0.weight", (c, 52, 4, 4))
        bt = take(f"{blk}.lastconv.0.bias", (52,))
        num_ch = 5 if bi == blocks - 1 else 13
        k_out = 16 * num_ch
        assert k_out == last_out[bi]
        w = [0.0] * (k_out * 9 * c)
        b = [0.0] * k_out
        for uy in range(4):
            py, sy = uy >> 1, uy & 1
            for ux in range(4):
                px, sx = ux >> 1, ux & 1
                for co in range(num_ch):
                    co_t = co * 4 + sy * 2 + sx
                    o = (uy * 4 + ux) * num_ch + co
                    b[o] = bt.at(co_t)
                    for dr in (py, py + 1):
                        for dc in (px, px + 1):
                            base = ((o * 3 + dr) * 3 + dc) * c
                            ky, kx = 3 + py - 2 * dr, 3 + px - 2 * dc
                            for ci in range(c):
                                w[base + ci] = wt.at(ci, co_t, ky, kx)
        payload += f16(w) + f16(b)

    left = sorted(k for k in set(sd) - used if not k.startswith(TRAINING_ONLY))
    assert not left, f"unused non-training weights: {left}"

    checksum = 2166136261
    for byte in payload:
        checksum = ((checksum ^ byte) * 16777619) & 0xFFFFFFFF
    payload += struct.pack("<I", checksum)

    def pad6(arr):
        return arr + [0] * (6 - len(arr))

    flags = 0x7  # bit 0: ResConv, bit 1: compact 5-ch final block, bit 2: identity (+x) folded into center tap
    header = struct.pack(
        "<8s8I24IQ32s",
        b"AFXRIFE2",
        300,
        cfg["id"],
        blocks,
        CONVBLOCK,
        head_mid,
        head_out,
        align_px,
        flags,
        *pad6(c_list),
        *pad6(in_pad),
        *pad6(scale_list),
        *pad6(last_out),
        len(payload),
        sha,
    )
    assert len(header) == 176, len(header)
    data = header + bytes(payload)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_bytes(data)
    print(
        f"{out}: model=RIFE {model_name}, {len(data)} bytes ({len(data)/1048576:.2f} MiB), "
        f"sha256={hashlib.sha256(data).hexdigest()}, src_sha256={sha.hex()}"
    )


if __name__ == "__main__":
    main()
