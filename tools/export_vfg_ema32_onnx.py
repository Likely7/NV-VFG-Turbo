#!/usr/bin/env python3
"""
Build split static-shape FP16 ONNX models directly from NVIDIA's untouched
nvVFXVideoFrameGeneration.dll (.rsrc FGXEMA32 resource):
  1) vfg_ema32_backbone_<WxH>_fp16.onnx  (runs ONCE per source frame pair!)
       inputs:  imgs_pad [2, 3, H_pad, W_pad] (fp16, already downscaled + replicate padded)
       outputs: b4_mot_ps [2, 16, H_pad/2, W_pad/2] (fp16, pre-PS2-PS2!)
                b4_app_ps [2, 16, H_pad/2, W_pad/2] (fp16, pre-PS2-PS2!)
                b5_mot_ps [2, 32, H_pad/4, W_pad/4] (fp16, pre-PS2-PS2!)
                b5_app_ps [2, 32, H_pad/4, W_pad/4] (fp16, pre-PS2-PS2!)
  2) vfg_ema32_flow_<WxH>_fp16.onnx      (runs per subframe t in (0,1), very light!)
       inputs:  imgs_pad [2, 3, H_pad, W_pad] (fp16)
                b4_mot_ps [2, 16, H_pad/2, W_pad/2] (fp16)
                b4_app_ps [2, 16, H_pad/2, W_pad/2] (fp16)
                b5_mot_ps [2, 32, H_pad/4, W_pad/4] (fp16)
                b5_app_ps [2, 32, H_pad/4, W_pad/4] (fp16)
                timestep  [1, 1, 1, 1]              (fp16)
       outputs: flow [1, 8, H_pad, W_pad] (fp16)
                mask [1, 4, H_pad, W_pad] (fp16)

Notice how moving PixelShuffle(2)->PixelShuffle(2) into the backbone means
flow_head does ZERO PixelShuffle per subframe!
"""
import argparse, math, os, struct, sys
import numpy as np

# Allow loading onnx / onnxruntime from local cache if not in global site-packages
for extra_site in [r"E:\项目\Veyra\tmp\codex-black-level-runtime-20261123\python"]:
    if os.path.isdir(extra_site) and extra_site not in sys.path:
        sys.path.append(extra_site)

import onnx
from onnx import TensorProto, helper, numpy_helper


def load_fgxema32_fp16(dll_path):
    with open(dll_path, "rb") as f:
        data = f.read()
    off = data.find(b"FGXEMA32")
    if off == -1:
        raise RuntimeError(f"FGXEMA32 resource not found in {dll_path}")
    magic, ver, count = struct.unpack_from("<8sII", data, off)
    pos = off + 16
    weights = {}
    for _ in range(count):
        nlen, ndim = struct.unpack_from("<II", data, pos)
        dims = struct.unpack_from("<8Q", data, pos + 8)[:ndim]
        dtype, nbytes = struct.unpack_from("<IQ", data, pos + 72)
        name = data[pos + 84 : pos + 84 + nlen].decode("latin1")
        raw = data[pos + 84 + nlen : pos + 84 + nlen + nbytes]
        pos += 84 + nlen + nbytes
        if ".__fgx_" in name or name.startswith("unet."):
            continue
        if dtype != 2:
            raise RuntimeError(f"Unexpected dtype {dtype} for {name}")
        weights[name] = np.frombuffer(raw, dtype=np.float16).copy().reshape(dims)
    return weights


def compute_flow_dims(src_w, src_h, target_short=540):
    """Exact NVIDIA VFG High flow resolution + mult-32 symmetric padding geometry."""
    short = min(src_w, src_h)
    scale = min(1.0, float(target_short) / float(short))
    fw = max(32, int(round(src_w * scale)))
    fh = max(32, int(round(src_h * scale)))
    # Round to even first if needed (1920x1080 @540 -> 960x540, @480 -> 854->854 or 864)
    # Pad up to multiple of 32 symmetrically (top = (Hpad-H)//2, left = (Wpad-W)//2)
    w_pad = ((fw + 31) // 32) * 32
    h_pad = ((fh + 31) // 32) * 32
    pad_t = (h_pad - fh) // 2
    pad_b = h_pad - fh - pad_t
    pad_l = (w_pad - fw) // 2
    pad_r = w_pad - fw - pad_l
    return fw, fh, w_pad, h_pad, pad_l, pad_r, pad_t, pad_b


class GraphBuilder:
    def __init__(self, prefix=""):
        self.nodes = []
        self.inits = {}
        self.uid = 0
        self.prefix = prefix

    def next_name(self, hint="t"):
        self.uid += 1
        return f"{self.prefix}{hint}_{self.uid}"

    def const_fp16(self, arr, name=None):
        arr = np.ascontiguousarray(arr, dtype=np.float16)
        n = name or self.next_name("c16")
        if n not in self.inits:
            self.inits[n] = numpy_helper.from_array(arr, name=n)
        return n

    def const_fp32(self, arr, name=None):
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        n = name or self.next_name("c32")
        if n not in self.inits:
            self.inits[n] = numpy_helper.from_array(arr, name=n)
        return n

    def const_i64(self, vals, name=None):
        arr = np.array(vals, dtype=np.int64)
        n = name or self.next_name("ci64")
        if n not in self.inits:
            self.inits[n] = numpy_helper.from_array(arr, name=n)
        return n

    def op(self, op_type, inputs, outputs=None, name=None, **attrs):
        if outputs is None:
            outputs = [self.next_name(op_type.lower())]
        elif isinstance(outputs, str):
            outputs = [outputs]
        self.nodes.append(helper.make_node(op_type, inputs, outputs, name=name or self.next_name(f"n_{op_type}"), **attrs))
        return outputs[0] if len(outputs) == 1 else outputs

    def conv2d(self, x, w_arr, b_arr=None, stride=1, pad=1, dilation=1, groups=1, tag="conv"):
        wn = self.const_fp16(w_arr, f"{tag}_w")
        ins = [x, wn]
        if b_arr is not None:
            ins.append(self.const_fp16(b_arr, f"{tag}_b"))
        kh, kw = w_arr.shape[2], w_arr.shape[3]
        return self.op(
            "Conv", ins, name=f"{tag}",
            kernel_shape=[kh, kw],
            strides=[stride, stride],
            pads=[pad, pad, pad, pad],
            dilations=[dilation, dilation],
            group=groups,
        )

    def prelu(self, x, slope_arr, tag="prelu"):
        sn = self.const_fp16(slope_arr.reshape(-1, 1, 1), f"{tag}_s")
        return self.op("PRelu", [x, sn], name=tag)

    def conv_prelu(self, x, weights, wk, bk, pk, stride=1, tag="cp"):
        y = self.conv2d(x, weights[wk], weights[bk], stride=stride, pad=1, tag=tag)
        return self.prelu(y, weights[pk], tag=f"{tag}_prelu")

    def reshape(self, x, shape, tag="reshape"):
        sh = self.const_i64(shape)
        return self.op("Reshape", [x, sh], name=self.next_name(tag))

    def transpose(self, x, perm, tag="tr"):
        return self.op("Transpose", [x], name=self.next_name(tag), perm=list(perm))

    def layer_norm(self, x, w_arr, b_arr, eps=1e-5, tag="ln"):
        wn = self.const_fp16(w_arr, f"{tag}_w")
        bn = self.const_fp16(b_arr, f"{tag}_b")
        return self.op("LayerNormalization", [x, wn, bn], name=tag, axis=-1, epsilon=eps)

    def linear(self, x, w_arr, b_arr, tag="lin"):
        # Note: FGXEMA32 linear weights are ALREADY stored as (in_features, out_features)!
        wn = self.const_fp16(w_arr, f"{tag}_w")
        bn = self.const_fp16(b_arr, f"{tag}_b")
        mm = self.op("MatMul", [x, wn], name=f"{tag}_mm")
        return self.op("Add", [mm, bn], name=f"{tag}_add")

    def gelu_tanh(self, x, tag="gelu"):
        # Standard tanh-approx GELU using pure DML ops (works on every opset/DML version):
        # 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
        c_half = self.const_fp16(np.array(0.5, dtype=np.float16), "const_half")
        c_one  = self.const_fp16(np.array(1.0, dtype=np.float16), "const_one")
        c_k0   = self.const_fp16(np.array(0.044715, dtype=np.float16), "const_gelu_k0")
        c_k1   = self.const_fp16(np.array(math.sqrt(2.0 / math.pi), dtype=np.float16), "const_gelu_k1")
        x2 = self.op("Mul", [x, x])
        x3 = self.op("Mul", [x2, x])
        t1 = self.op("Mul", [c_k0, x3])
        t2 = self.op("Add", [x, t1])
        t3 = self.op("Mul", [c_k1, t2])
        th = self.op("Tanh", [t3])
        p1 = self.op("Add", [c_one, th])
        hx = self.op("Mul", [c_half, x])
        return self.op("Mul", [hx, p1], name=tag)

    def slice_axes(self, x, starts, ends, axes, tag="slice"):
        return self.op("Slice", [x, self.const_i64(starts), self.const_i64(ends), self.const_i64(axes)], name=self.next_name(tag))

    def pad_const(self, x, pads, val=0.0, tag="pad"):
        return self.op("Pad", [x, self.const_i64(pads), self.const_fp16(np.array(val, dtype=np.float16))],
                       name=self.next_name(tag), mode="constant")

    def roll_hw(self, x_nhwc, H, W, shift_y, shift_x, tag="roll"):
        # Pure Concat+Slice cyclic roll (100% native DirectML, no unsupported Roll op!)
        sy = shift_y % H
        sx = shift_x % W
        cur = x_nhwc
        if sy != 0:
            # torch.roll(x, shifts=-k) puts [k:] first, then [:k]
            split = (H - sy) % H
            a = self.slice_axes(cur, [split], [H], [1])
            b = self.slice_axes(cur, [0], [split], [1])
            cur = self.op("Concat", [a, b], axis=1)
        if sx != 0:
            split = (W - sx) % W
            a = self.slice_axes(cur, [split], [W], [2])
            b = self.slice_axes(cur, [0], [split], [2])
            cur = self.op("Concat", [a, b], axis=2)
        return cur

    def resize_bilinear(self, x, out_h, out_w, tag="resize"):
        # ONNX Resize with sizes (opset 11+): inputs = [X, roi="", scales="", sizes]
        sizes = self.const_i64([x_dim for x_dim in [0, 0, out_h, out_w]])  # caller sets N, C!
        raise NotImplementedError("Use resize_bilinear_4d with explicit N,C")

    def resize_bilinear_4d(self, x, N, C, out_h, out_w, tag="resize"):
        sizes = self.const_i64([N, C, out_h, out_w])
        return self.op(
            "Resize", [x, "", "", sizes], name=self.next_name(tag),
            mode="linear",
            coordinate_transformation_mode="half_pixel",
        )

    def ps2_ps2(self, x, tag="ps"):
        y = self.op("DepthToSpace", [x], name=self.next_name(f"{tag}_1"), blocksize=2, mode="CRD")
        return self.op("DepthToSpace", [y], name=self.next_name(f"{tag}_2"), blocksize=2, mode="CRD")


def make_swin_mask_np(H, W, pad_l, pad_r, pad_t, pad_b, shift, ws=7):
    Hp, Wp = H + pad_t + pad_b, W + pad_l + pad_r
    h_cuts = sorted({0, pad_t, Hp - pad_b, Hp} | ({Hp - ws, Hp - shift} if shift > 0 else set()))
    w_cuts = sorted({0, pad_l, Wp - pad_r, Wp} | ({Wp - ws, Wp - shift} if shift > 0 else set()))
    img_mask = np.zeros((Hp, Wp), dtype=np.int32)
    cnt = 0
    for i in range(len(h_cuts) - 1):
        for j in range(len(w_cuts) - 1):
            img_mask[h_cuts[i]:h_cuts[i+1], w_cuts[j]:w_cuts[j+1]] = cnt
            cnt += 1
    nWh, nWw = Hp // ws, Wp // ws
    mw = img_mask.reshape(nWh, ws, nWw, ws).transpose(0, 2, 1, 3).reshape(nWh * nWw, ws * ws)
    am = np.where(mw[:, :, None] != mw[:, None, :], -100.0, 0.0).astype(np.float16)
    # Tile for batch=2 -> shape (2*nW, 1, 49, 49)
    return np.concatenate([am, am], axis=0)[:, None, :, :]


def make_cor_embed_np(H, W, pad_l, pad_r, pad_t, pad_b, shift, cew, ceb, ws=7):
    Hp, Wp = H + pad_t + pad_b, W + pad_l + pad_r
    xs = np.linspace(-1.0, 1.0, W, dtype=np.float32)
    ys = np.linspace(-1.0, 1.0, H, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")  # (H, W)
    coords = np.zeros((Hp, Wp, 2), dtype=np.float32)
    coords[pad_t:pad_t+H, pad_l:pad_l+W, 0] = xx
    coords[pad_t:pad_t+H, pad_l:pad_l+W, 1] = yy
    if shift > 0:
        coords = np.roll(coords, shift=(-shift, -shift), axis=(0, 1))
    cor = coords @ cew.astype(np.float32) + ceb.astype(np.float32)  # (Hp, Wp, md)
    nWh, nWw = Hp // ws, Wp // ws
    md = cor.shape[-1]
    cor_win = cor.reshape(nWh, ws, nWw, ws, md).transpose(0, 2, 1, 3, 4).reshape(1, nWh * nWw, ws * ws, md)
    return np.concatenate([cor_win, cor_win], axis=0).astype(np.float16)  # (2, nW, 49, md)


def build_transformer_stage(gb, x_nhwc, H, W, prefix, depth, C, num_heads, motion_dim, weights):
    ws = 7
    Hp = ((H + ws - 1) // ws) * ws
    Wp = ((W + ws - 1) // ws) * ws
    pad_t = (Hp - H) // 2
    pad_b = Hp - H - pad_t
    pad_l = (Wp - W) // 2
    pad_r = Wp - W - pad_l
    nWh, nWw = Hp // ws, Wp // ws
    nW = nWh * nWw
    hd = C // num_heads
    md_h = motion_dim // num_heads
    scale_val = np.array(hd ** -0.5, dtype=np.float16)
    c_scale = gb.const_fp16(scale_val, f"{prefix}_scale")

    motions = []
    x = x_nhwc  # (2, H, W, C)
    for bi in range(depth):
        bp = f"{prefix}.{bi}"
        tag = f"b{C}_{bi}"
        shift = 3 if (bi % 2 == 1) else 0

        # Zero-pad symmetrically in NHWC: pads = [N_b, H_b, W_b, C_b, N_e, H_e, W_e, C_e]
        xp = gb.pad_const(x, [0, pad_t, pad_l, 0, 0, pad_b, pad_r, 0], 0.0, tag=f"{tag}_pad")
        if shift > 0:
            xp = gb.roll_hw(xp, Hp, Wp, -shift, -shift, tag=f"{tag}_roll")
        xn1 = gb.layer_norm(xp, weights[f"{bp}.norm1.weight"], weights[f"{bp}.norm1.bias"], tag=f"{tag}_ln1")

        # Window partition: (2, nWh, 7, nWw, 7, C) -> (2, nWh, nWw, 7, 7, C) -> (2, nW, 49, C)
        n1_6d = gb.reshape(xn1, [2, nWh, ws, nWw, ws, C])
        n1_tr = gb.transpose(n1_6d, [0, 1, 3, 2, 4, 5])
        n1_win = gb.reshape(n1_tr, [2, nW, 49, C])

        # Frame swap for cross-frame KV: [n1_win[1], n1_win[0]]
        f0 = gb.slice_axes(n1_win, [0], [1], [0])
        f1 = gb.slice_axes(n1_win, [1], [2], [0])
        n1_swap = gb.op("Concat", [f1, f0], axis=0)

        # Q, KV projections
        q_win  = gb.linear(n1_win,  weights[f"{bp}.attn.q.weight"],  weights[f"{bp}.attn.q.bias"],  tag=f"{tag}_q")
        kv_win = gb.linear(n1_swap, weights[f"{bp}.attn.kv.weight"], weights[f"{bp}.attn.kv.bias"], tag=f"{tag}_kv")

        # Split KV -> K (C), V (C)
        k_win = gb.slice_axes(kv_win, [0], [C], [3])
        v_win = gb.slice_axes(kv_win, [C], [2 * C], [3])

        # Reshape Q, K, V to (2*nW, nH, 49, hd)
        q_h = gb.transpose(gb.reshape(q_win, [2 * nW, 49, num_heads, hd]), [0, 2, 1, 3])
        k_h = gb.transpose(gb.reshape(k_win, [2 * nW, 49, num_heads, hd]), [0, 2, 3, 1])  # already transposed K^T!
        v_h = gb.transpose(gb.reshape(v_win, [2 * nW, 49, num_heads, hd]), [0, 2, 1, 3])

        # Precomputed constant cor_embed_win (2, nW, 49, md) and (2*nW, nH, 49, md_h)
        cor_np = make_cor_embed_np(H, W, pad_l, pad_r, pad_t, pad_b, shift,
                                   weights[f"{bp}.attn.cor_embed.weight"], weights[f"{bp}.attn.cor_embed.bias"], ws)
        cor_win_c = gb.const_fp16(cor_np, f"{tag}_cor_win")
        cor_h_np = cor_np.reshape(2 * nW, 49, num_heads, md_h).transpose(0, 2, 1, 3)
        cor_h_c = gb.const_fp16(cor_h_np, f"{tag}_cor_h")

        # V_cat = [V_h, cor_h] -> (2*nW, nH, 49, hd + md_h)
        v_cat = gb.op("Concat", [v_h, cor_h_c], axis=3)

        # Scaled dot-product attention + static Swin/pad mask
        logits = gb.op("MatMul", [q_h, k_h])
        logits = gb.op("Mul", [logits, c_scale])
        mask_np = make_swin_mask_np(H, W, pad_l, pad_r, pad_t, pad_b, shift, ws)
        mask_c = gb.const_fp16(mask_np, f"{tag}_mask")
        logits = gb.op("Add", [logits, mask_c])
        attn = gb.op("Softmax", [logits], axis=-1)

        # out = (attn @ v_cat) -> (2, nW, 49, C + md) -> split [:C] and [C:]
        out_h = gb.op("MatMul", [attn, v_cat])  # (2*nW, nH, 49, hd + md_h)
        out_tr = gb.transpose(out_h, [0, 2, 1, 3])
        out_flat = gb.reshape(out_tr, [2, nW, 49, C + motion_dim])
        app_win = gb.slice_axes(out_flat, [0], [C], [3])
        mot_win = gb.slice_axes(out_flat, [C], [C + motion_dim], [3])

        # Motion branch: motion_proj(mot_win - cor_win) -> unwindow -> unroll -> crop -> NCHW
        mot_diff = gb.op("Sub", [mot_win, cor_win_c])
        mot_proj = gb.linear(mot_diff, weights[f"{bp}.attn.motion_proj.weight"], weights[f"{bp}.attn.motion_proj.bias"], tag=f"{tag}_mproj")
        mot_6d = gb.reshape(mot_proj, [2, nWh, nWw, ws, ws, motion_dim])
        mot_sp = gb.reshape(gb.transpose(mot_6d, [0, 1, 3, 2, 4, 5]), [2, Hp, Wp, motion_dim])
        if shift > 0:
            mot_sp = gb.roll_hw(mot_sp, Hp, Wp, shift, shift, tag=f"{tag}_munroll")
        mot_crop = gb.slice_axes(mot_sp, [pad_t, pad_l], [pad_t + H, pad_l + W], [1, 2])
        motions.append(gb.transpose(mot_crop, [0, 3, 1, 2]))  # (2, md, H, W)

        # Appearance branch: res = n1_win + proj(app_win) -> unwindow -> unroll -> crop
        app_proj = gb.linear(app_win, weights[f"{bp}.attn.proj.weight"], weights[f"{bp}.attn.proj.bias"], tag=f"{tag}_aproj")
        res_win = gb.op("Add", [n1_win, app_proj])
        res_6d = gb.reshape(res_win, [2, nWh, nWw, ws, ws, C])
        res_sp = gb.reshape(gb.transpose(res_6d, [0, 1, 3, 2, 4, 5]), [2, Hp, Wp, C])
        if shift > 0:
            res_sp = gb.roll_hw(res_sp, Hp, Wp, shift, shift, tag=f"{tag}_runroll")
        x_mid = gb.slice_axes(res_sp, [pad_t, pad_l], [pad_t + H, pad_l + W], [1, 2])

        # MLP: norm2 -> fc1 -> dwconv(3x3, groups=4C) -> gelu -> fc2 + x_mid
        xn2 = gb.layer_norm(x_mid, weights[f"{bp}.norm2.weight"], weights[f"{bp}.norm2.bias"], tag=f"{tag}_ln2")
        fc1 = gb.linear(xn2, weights[f"{bp}.mlp.fc1.weight"], weights[f"{bp}.mlp.fc1.bias"], tag=f"{tag}_fc1")
        fc1_nchw = gb.transpose(fc1, [0, 3, 1, 2])
        dw = gb.conv2d(fc1_nchw, weights[f"{bp}.mlp.dwconv.dwconv.weight"], weights[f"{bp}.mlp.dwconv.dwconv.bias"],
                       stride=1, pad=1, groups=C * 4, tag=f"{tag}_dw")
        dw_nhwc = gb.transpose(dw, [0, 2, 3, 1])
        ge = gb.gelu_tanh(dw_nhwc, tag=f"{tag}_gelu")
        fc2 = gb.linear(ge, weights[f"{bp}.mlp.fc2.weight"], weights[f"{bp}.mlp.fc2.bias"], tag=f"{tag}_fc2")
        x = gb.op("Add", [x_mid, fc2], name=f"{tag}_out")

    mot_cat = gb.op("Concat", motions, axis=1)  # (2, depth*md, H, W)
    return x, mot_cat


def build_backbone_onnx(weights, h_pad, w_pad):
    gb = GraphBuilder("bb_")
    imgs_in = "imgs_pad"

    # Stage 1: CNN stem
    f1 = gb.conv_prelu(imgs_in, weights, "feature_bone.block1.conv.0.weight", "feature_bone.block1.conv.0.bias", "feature_bone.block1.conv.1.weight", 1, "b1_c0")
    f1 = gb.conv_prelu(f1,      weights, "feature_bone.block1.conv.2.weight", "feature_bone.block1.conv.2.bias", "feature_bone.block1.conv.3.weight", 1, "b1_c1")
    f2 = gb.conv_prelu(f1,      weights, "feature_bone.patch_embed2.0.weight", "feature_bone.patch_embed2.0.bias", "feature_bone.patch_embed2.1.weight", 2, "pe2")
    f2 = gb.conv_prelu(f2,      weights, "feature_bone.block2.conv.0.weight", "feature_bone.block2.conv.0.bias", "feature_bone.block2.conv.1.weight", 1, "b2_c0")
    f2 = gb.conv_prelu(f2,      weights, "feature_bone.block2.conv.2.weight", "feature_bone.block2.conv.2.bias", "feature_bone.block2.conv.3.weight", 1, "b2_c1")
    f3 = gb.conv_prelu(f2,      weights, "feature_bone.patch_embed3.0.weight", "feature_bone.patch_embed3.0.bias", "feature_bone.patch_embed3.1.weight", 2, "pe3")
    f3 = gb.conv_prelu(f3,      weights, "feature_bone.block3.conv.0.weight", "feature_bone.block3.conv.0.bias", "feature_bone.block3.conv.1.weight", 1, "b3_c0")
    f3 = gb.conv_prelu(f3,      weights, "feature_bone.block3.conv.2.weight", "feature_bone.block3.conv.2.bias", "feature_bone.block3.conv.3.weight", 1, "b3_c1")

    # Stage 2: patch_embed4 (7 multi-scale dilated branches -> 224 -> 256 + LN)
    branches = [
        gb.conv2d(f3, weights["feature_bone.patch_embed4.layers.0.weight"], weights["feature_bone.patch_embed4.layers.0.bias"], stride=2, pad=1, dilation=1, tag="pe4_l0"),
        gb.conv2d(f2, weights["feature_bone.patch_embed4.layers.1.weight"], weights["feature_bone.patch_embed4.layers.1.bias"], stride=4, pad=1, dilation=1, tag="pe4_l1"),
        gb.conv2d(f2, weights["feature_bone.patch_embed4.layers.2.weight"], weights["feature_bone.patch_embed4.layers.2.bias"], stride=4, pad=2, dilation=2, tag="pe4_l2"),
        gb.conv2d(f1, weights["feature_bone.patch_embed4.layers.3.weight"], weights["feature_bone.patch_embed4.layers.3.bias"], stride=8, pad=1, dilation=1, tag="pe4_l3"),
        gb.conv2d(f1, weights["feature_bone.patch_embed4.layers.4.weight"], weights["feature_bone.patch_embed4.layers.4.bias"], stride=8, pad=2, dilation=2, tag="pe4_l4"),
        gb.conv2d(f1, weights["feature_bone.patch_embed4.layers.5.weight"], weights["feature_bone.patch_embed4.layers.5.bias"], stride=8, pad=3, dilation=3, tag="pe4_l5"),
        gb.conv2d(f1, weights["feature_bone.patch_embed4.layers.6.weight"], weights["feature_bone.patch_embed4.layers.6.bias"], stride=8, pad=4, dilation=4, tag="pe4_l6"),
    ]
    p4_cat = gb.op("Concat", branches, axis=1)
    p4_proj = gb.conv2d(p4_cat, weights["feature_bone.patch_embed4.proj.weight"], weights["feature_bone.patch_embed4.proj.bias"], stride=1, pad=0, tag="pe4_proj")
    p4_nhwc = gb.transpose(p4_proj, [0, 2, 3, 1])
    p4_norm = gb.layer_norm(p4_nhwc, weights["feature_bone.patch_embed4.norm.weight"], weights["feature_bone.patch_embed4.norm.bias"], tag="pe4_ln")

    # Stage 3: block4 (H/8, W/8, C=256, nH=8, md=64)
    h8, w8 = h_pad // 8, w_pad // 8
    b4_out, b4_mot = build_transformer_stage(gb, p4_norm, h8, w8, "feature_bone.block4", 4, 256, 8, 64, weights)
    b4_sn = gb.layer_norm(b4_out, weights["feature_bone.norm4.weight"], weights["feature_bone.norm4.bias"], tag="norm4")
    b4_app = gb.transpose(b4_sn, [0, 3, 1, 2])  # (2, 256, h8, w8)

    # Stage 4: patch_embed5 + block5 (H/16, W/16, C=512, nH=16, md=128)
    p5_conv = gb.conv2d(b4_app, weights["feature_bone.patch_embed5.proj.weight"], weights["feature_bone.patch_embed5.proj.bias"], stride=2, pad=1, tag="pe5_proj")
    p5_nhwc = gb.transpose(p5_conv, [0, 2, 3, 1])
    p5_norm = gb.layer_norm(p5_nhwc, weights["feature_bone.patch_embed5.norm.weight"], weights["feature_bone.patch_embed5.norm.bias"], tag="pe5_ln")
    h16, w16 = h_pad // 16, w_pad // 16
    b5_out, b5_mot = build_transformer_stage(gb, p5_norm, h16, w16, "feature_bone.block5", 4, 512, 16, 128, weights)
    b5_sn = gb.layer_norm(b5_out, weights["feature_bone.norm5.weight"], weights["feature_bone.norm5.bias"], tag="norm5")
    b5_app = gb.transpose(b5_sn, [0, 3, 1, 2])  # (2, 512, h16, w16)

    # Pre-apply PS2->PS2 inside backbone so flow_head runs even faster per subframe!
    b4_mot_ps = gb.ps2_ps2(b4_mot, "b4_mot_ps")  # (2, 16, h_pad/2, w_pad/2)
    b4_app_ps = gb.ps2_ps2(b4_app, "b4_app_ps")  # (2, 16, h_pad/2, w_pad/2)
    b5_mot_ps = gb.ps2_ps2(b5_mot, "b5_mot_ps")  # (2, 32, h_pad/4, w_pad/4)
    b5_app_ps = gb.ps2_ps2(b5_app, "b5_app_ps")  # (2, 32, h_pad/4, w_pad/4)
    # Rename final outputs cleanly via Identity
    gb.op("Identity", [b4_mot_ps], outputs="b4_mot_ps")
    gb.op("Identity", [b4_app_ps], outputs="b4_app_ps")
    gb.op("Identity", [b5_mot_ps], outputs="b5_mot_ps")
    gb.op("Identity", [b5_app_ps], outputs="b5_app_ps")

    h2, w2 = h_pad // 2, w_pad // 2
    h4, w4 = h_pad // 4, w_pad // 4
    graph = helper.make_graph(
        gb.nodes,
        "vfg_ema32_backbone",
        inputs=[helper.make_tensor_value_info("imgs_pad", TensorProto.FLOAT16, [2, 3, h_pad, w_pad])],
        outputs=[
            helper.make_tensor_value_info("b4_mot_ps", TensorProto.FLOAT16, [2, 16, h2, w2]),
            helper.make_tensor_value_info("b4_app_ps", TensorProto.FLOAT16, [2, 16, h2, w2]),
            helper.make_tensor_value_info("b5_mot_ps", TensorProto.FLOAT16, [2, 32, h4, w4]),
            helper.make_tensor_value_info("b5_app_ps", TensorProto.FLOAT16, [2, 32, h4, w4]),
        ],
        initializer=list(gb.inits.values()),
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return model


def build_flow_head_onnx(weights, h_pad, w_pad):
    gb = GraphBuilder("fh_")
    h2, w2 = h_pad // 2, w_pad // 2
    h4, w4 = h_pad // 4, w_pad // 4

    c_one  = gb.const_fp16(np.array(1.0, dtype=np.float16), "c_one")
    c_half = gb.const_fp16(np.array(0.5, dtype=np.float16), "c_half")
    c_two  = gb.const_fp16(np.array(2.0, dtype=np.float16), "c_two")
    c_four = gb.const_fp16(np.array(4.0, dtype=np.float16), "c_four")

    t_in = "timestep"  # (1, 1, 1, 1) fp16
    one_minus_t = gb.op("Sub", [c_one, t_in])

    # Split pair inputs -> prev (1,C,H,W) and curr (1,C,H,W)
    prev_img = gb.slice_axes("imgs_pad", [0], [1], [0])
    curr_img = gb.slice_axes("imgs_pad", [1], [2], [0])
    b5_m0_raw = gb.slice_axes("b5_mot_ps", [0], [1], [0])
    b5_m1_raw = gb.slice_axes("b5_mot_ps", [1], [2], [0])
    b5_a0     = gb.slice_axes("b5_app_ps", [0], [1], [0])
    b5_a1     = gb.slice_axes("b5_app_ps", [1], [2], [0])

    b5_m0 = gb.op("Mul", [b5_m0_raw, t_in])
    b5_m1 = gb.op("Mul", [b5_m1_raw, one_minus_t])

    imgs_q = gb.resize_bilinear_4d("imgs_pad", 2, 3, h4, w4, "imgs_q")
    prev_q = gb.slice_axes(imgs_q, [0], [1], [0])
    curr_q = gb.slice_axes(imgs_q, [1], [2], [0])
    t_ones_q = gb.const_fp16(np.ones((1, 1, h4, w4), dtype=np.float16), "t_ones_q")
    t_map_q  = gb.op("Mul", [t_ones_q, t_in])

    # block.0: 32+32+32+32+3+3+1 = 135 ch @ (h4, w4)
    b0_in = gb.op("Concat", [b5_m0, b5_m1, b5_a0, b5_a1, prev_q, curr_q, t_map_q], axis=1)
    b0 = gb.conv_prelu(b0_in, weights, "block.0.conv.0.0.weight", "block.0.conv.0.0.bias", "block.0.conv.0.1.weight", 1, "blk0_c0")
    b0 = gb.conv_prelu(b0,    weights, "block.0.conv.1.0.weight", "block.0.conv.1.0.bias", "block.0.conv.1.1.weight", 1, "blk0_c1")
    b0 = gb.conv2d(b0, weights["block.0.conv.2.0.weight"], weights["block.0.conv.2.0.bias"], stride=1, pad=1, tag="blk0_c2")

    b0_f_raw = gb.slice_axes(b0, [0], [8], [1])
    b0_m_raw = gb.slice_axes(b0, [8], [12], [1])
    b0_flow_up = gb.resize_bilinear_4d(b0_f_raw, 1, 8, h_pad, w_pad, "b0_f_up")
    b0_flow = gb.op("Mul", [b0_flow_up, c_four])
    b0_mask = gb.resize_bilinear_4d(b0_m_raw, 1, 4, h_pad, w_pad, "b0_m_up")

    # 4-way backward warp at (h_pad, w_pad) using ONNX GridSample (cast to FP32 for exact precision & DML compat!)
    xs = np.arange(w_pad, dtype=np.float32)
    ys = np.arange(h_pad, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys, indexing="xy")  # (H, W)
    base_grid = np.stack([2.0 * xx / (w_pad - 1) - 1.0, 2.0 * yy / (h_pad - 1) - 1.0], axis=-1)[None, :, :, :]  # (1,H,W,2)
    flow_scale = np.array([2.0 / (w_pad - 1), 2.0 / (h_pad - 1)], dtype=np.float32).reshape(1, 1, 1, 2)
    c_base_grid  = gb.const_fp32(base_grid, "base_grid_fp32")
    c_flow_scale = gb.const_fp32(flow_scale, "flow_scale_fp32")

    prev_f32 = gb.op("Cast", [prev_img], to=TensorProto.FLOAT)
    curr_f32 = gb.op("Cast", [curr_img], to=TensorProto.FLOAT)
    b0_flow_f32 = gb.op("Cast", [b0_flow], to=TensorProto.FLOAT)

    def warp_f32(img_f32, f_start, tag):
        fl = gb.slice_axes(b0_flow_f32, [f_start], [f_start + 2], [1])  # (1, 2, H, W)
        fl_hwc = gb.transpose(fl, [0, 2, 3, 1])  # (1, H, W, 2)
        fl_norm = gb.op("Mul", [fl_hwc, c_flow_scale])
        grid = gb.op("Add", [c_base_grid, fl_norm])
        w_f32 = gb.op("GridSample", [img_f32, grid], name=tag, mode="bilinear", padding_mode="border", align_corners=1)
        return gb.op("Cast", [w_f32], to=TensorProto.FLOAT16)

    wp0 = warp_f32(prev_f32, 0, "warp_p0")
    wc0 = warp_f32(curr_f32, 2, "warp_c0")
    wp1 = warp_f32(prev_f32, 4, "warp_p1")
    wc1 = warp_f32(curr_f32, 6, "warp_c1")

    # block.1: 16+16+16+16 + 22 + 8 + 1 = 95 ch @ (h2, w2)
    extra = gb.op("Concat", [prev_img, curr_img, wp0, wc0, wp1, wc1, b0_mask], axis=1)  # (1, 22, H, W)
    extra_h = gb.resize_bilinear_4d(extra, 1, 22, h2, w2, "extra_h")
    flow_h  = gb.op("Mul", [gb.resize_bilinear_4d(b0_flow, 1, 8, h2, w2, "flow_h"), c_half])

    b4_m0 = gb.op("Mul", [gb.slice_axes("b4_mot_ps", [0], [1], [0]), t_in])
    b4_m1 = gb.op("Mul", [gb.slice_axes("b4_mot_ps", [1], [2], [0]), one_minus_t])
    b4_a0 = gb.slice_axes("b4_app_ps", [0], [1], [0])
    b4_a1 = gb.slice_axes("b4_app_ps", [1], [2], [0])
    t_ones_h = gb.const_fp16(np.ones((1, 1, h2, w2), dtype=np.float16), "t_ones_h")
    t_map_h  = gb.op("Mul", [t_ones_h, t_in])

    b1_in = gb.op("Concat", [b4_m0, b4_m1, b4_a0, b4_a1, extra_h, flow_h, t_map_h], axis=1)
    b1 = gb.conv_prelu(b1_in, weights, "block.1.conv.0.0.weight", "block.1.conv.0.0.bias", "block.1.conv.0.1.weight", 1, "blk1_c0")
    b1 = gb.conv_prelu(b1,    weights, "block.1.conv.1.0.weight", "block.1.conv.1.0.bias", "block.1.conv.1.1.weight", 1, "blk1_c1")
    b1 = gb.conv2d(b1, weights["block.1.conv.2.0.weight"], weights["block.1.conv.2.0.bias"], stride=1, pad=1, tag="blk1_c2")

    b1_df = gb.op("Mul", [gb.resize_bilinear_4d(gb.slice_axes(b1, [0], [8], [1]), 1, 8, h_pad, w_pad, "b1_f_up"), c_two])
    b1_dm = gb.resize_bilinear_4d(gb.slice_axes(b1, [8], [12], [1]), 1, 4, h_pad, w_pad, "b1_m_up")
    gb.op("Add", [b0_flow, b1_df], outputs="flow")
    gb.op("Add", [b0_mask, b1_dm], outputs="mask")

    graph = helper.make_graph(
        gb.nodes,
        "vfg_ema32_flow_head",
        inputs=[
            helper.make_tensor_value_info("imgs_pad",  TensorProto.FLOAT16, [2, 3, h_pad, w_pad]),
            helper.make_tensor_value_info("b4_mot_ps", TensorProto.FLOAT16, [2, 16, h2, w2]),
            helper.make_tensor_value_info("b4_app_ps", TensorProto.FLOAT16, [2, 16, h2, w2]),
            helper.make_tensor_value_info("b5_mot_ps", TensorProto.FLOAT16, [2, 32, h4, w4]),
            helper.make_tensor_value_info("b5_app_ps", TensorProto.FLOAT16, [2, 32, h4, w4]),
            helper.make_tensor_value_info("timestep",  TensorProto.FLOAT16, [1, 1, 1, 1]),
        ],
        outputs=[
            helper.make_tensor_value_info("flow", TensorProto.FLOAT16, [1, 8, h_pad, w_pad]),
            helper.make_tensor_value_info("mask", TensorProto.FLOAT16, [1, 4, h_pad, w_pad]),
        ],
        initializer=list(gb.inits.values()),
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)])
    model.ir_version = 9
    return model


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dll", required=True, help="Path to untouched nvVFXVideoFrameGeneration.dll")
    ap.add_argument("--out-dir", required=True, help="Output directory for ONNX FP16 models")
    ap.add_argument("--src-w", type=int, default=1920)
    ap.add_argument("--src-h", type=int, default=1080)
    ap.add_argument("--flow-res", type=int, default=540)
    ap.add_argument("--verify-dump", default="", help="Optional golden dump dir to verify ONNX Runtime CPU outputs")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    fw, fh, w_pad, h_pad, pl, pr, pt, pb = compute_flow_dims(args.src_w, args.src_h, args.flow_res)
    print(f"Source {args.src_w}x{args.src_h} @ flowRes={args.flow_res}p -> flow={fw}x{fh} padded={w_pad}x{h_pad} (l={pl},r={pr},t={pt},b={pb})")

    weights = load_fgxema32_fp16(args.dll)
    print(f"Loaded {len(weights)} active FGXEMA32 FP16 tensors ({sum(v.nbytes for v in weights.values())/(1024*1024):.2f} MiB)")

    m_bb = build_backbone_onnx(weights, h_pad, w_pad)
    onnx.checker.check_model(m_bb)
    p_bb = os.path.join(args.out_dir, f"vfg_ema32_backbone_{w_pad}x{h_pad}_fp16.onnx")
    onnx.save(m_bb, p_bb)
    print(f"Saved {p_bb} ({os.path.getsize(p_bb)/(1024*1024):.2f} MiB, {len(m_bb.graph.node)} nodes)")

    m_fh = build_flow_head_onnx(weights, h_pad, w_pad)
    onnx.checker.check_model(m_fh)
    p_fh = os.path.join(args.out_dir, f"vfg_ema32_flow_{w_pad}x{h_pad}_fp16.onnx")
    onnx.save(m_fh, p_fh)
    print(f"Saved {p_fh} ({os.path.getsize(p_fh)/(1024*1024):.2f} MiB, {len(m_fh.graph.node)} nodes)")

    if args.verify_dump:
        import onnxruntime as ort
        p_res = np.fromfile(os.path.join(args.verify_dump, "act_prevResize_001.fp16.bin"), np.float16).reshape(1, 3, h_pad, w_pad)
        c_res = np.fromfile(os.path.join(args.verify_dump, "act_currResize_001.fp16.bin"), np.float16).reshape(1, 3, h_pad, w_pad)
        imgs_pad = np.concatenate([p_res, c_res], axis=0)
        g_flow = np.fromfile(os.path.join(args.verify_dump, "act_block1FlowNchw_001.fp16.bin"), np.float16).reshape(1, 8, h_pad, w_pad).astype(np.float32)
        g_mask = np.fromfile(os.path.join(args.verify_dump, "act_block1MaskNchw_001.fp16.bin"), np.float16).reshape(1, 4, h_pad, w_pad).astype(np.float32)

        print("Running ONNX Runtime CPU verification...")
        s_bb = ort.InferenceSession(p_bb, providers=["CPUExecutionProvider"])
        b4m, b4a, b5m, b5a = s_bb.run(None, {"imgs_pad": imgs_pad})
        s_fh = ort.InferenceSession(p_fh, providers=["CPUExecutionProvider"])
        flow, mask = s_fh.run(None, {
            "imgs_pad": imgs_pad, "b4_mot_ps": b4m, "b4_app_ps": b4a,
            "b5_mot_ps": b5m, "b5_app_ps": b5a,
            "timestep": np.array([[[[0.5]]]], dtype=np.float16),
        })
        df = np.abs(flow.astype(np.float32) - g_flow)
        dm = np.abs(mask.astype(np.float32) - g_mask)
        print(f"  ONNX FP16 flow vs RTX 5070 golden: max_abs={df.max():.6f} mae={df.mean():.6f}")
        print(f"  ONNX FP16 mask vs RTX 5070 golden: max_abs={dm.max():.6f} mae={dm.mean():.6f}")


if __name__ == "__main__":
    main()
