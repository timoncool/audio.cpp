"""Independent CPU/float32 checks for the pinned author checkpoint. No model imports."""
import sys
from pathlib import Path
import torch as t
import torch.nn.functional as F
from safetensors.torch import load_file

t.set_num_threads(4)
weights = load_file(Path(sys.argv[1]) / "weights/int8.safetensors")
w = {k: v.float() for k, v in weights.items() if k.startswith(("plbert.", "emo_flow."))}


def linear(x, p):
    return F.linear(x, w[p+".weight"], w.get(p+".bias"))


def norm(x, p):
    return F.rms_norm(x, (x.size(-1),), w[p+".weight"], 1.e-6)


def semantic(masked):
    ids = t.tensor([60, 25, 13, 61, 2, 34, 12, 35, 8, 3, 61])
    seg = t.tensor([0]*4+[1]*7)
    x = w["plbert.tok_emb.weight"][ids] + w["plbert.seg_emb.weight"][seg]
    angles = t.outer(t.arange(len(ids)).float(), 10000**(-t.arange(32)/32))

    def rotate(a):
        z = t.view_as_complex(a.contiguous().view(len(ids), 6, 32, 2))
        phase = t.polar(t.ones_like(angles), angles)
        return t.view_as_real(z * phase[:, None]).flatten(2).transpose(0, 1)

    for i in range(6):
        p = f"plbert.blocks.{i}"
        q, k, v = linear(norm(x, p+".ln1"), p+".qkv").view(len(ids), 3, 6, 64).unbind(1)
        q = rotate(norm(q, p+".q_norm"))
        k = rotate(norm(k, p+".k_norm"))
        mask = t.full((len(ids), len(ids)), -t.inf if masked else 0.)
        h = F.scaled_dot_product_attention(q, k, v.transpose(0, 1), attn_mask=mask)
        x += linear(h.transpose(0, 1).reshape(len(ids), 384), p+".c_proj")
        a, b = linear(norm(x, p+".ln2"), p+".mlp.w12").chunk(2, -1)
        x += linear(F.silu(a)*b, p+".mlp.c_proj")
    return norm(x, "plbert.ln_f")


def flow(cls):
    p = "emo_flow."
    text = t.cat([cls, t.tensor([0., 1., 0., -1.897119985])])
    emo = t.zeros(17)
    emo[[1, 11, 16]] = 1.

    def mlp(x, key, i):
        return linear(F.silu(linear(x, p+key+str(i))), p+key+str(i+2))

    def velocity(x, step):
        a = 100 * step * t.exp(-t.log(t.tensor(10000.))*t.arange(128)/127)
        c = mlp(t.cat([a.sin(), a.cos()]), "time_emb.", 1) + mlp(text, "txt_proj.", 0)
        c = c + t.stack([mlp(emo, "emo_proj.", 0), w[p+"null_emo"].reshape(-1)])
        h = linear(x, p+"in_proj")
        for j in range(6):
            prefix = p+f"blocks.{j}."
            shift, scale, gate = linear(F.silu(c), prefix+"ada.1").chunk(3, -1)
            y = F.layer_norm(h, (512,)) * (1+scale) + shift
            h = h + gate * linear(F.silu(linear(y, prefix+"fc1")), prefix+"fc2")
        out = F.layer_norm(h, (512,), w[p+"out_norm.weight"], w[p+"out_norm.bias"])
        yes, no = linear(out, p+"out_proj").unbind(0)
        return no + 2.2*(yes-no)

    x = t.arange(385).remainder(17).float()/8 - 1.
    for k in range(8):
        mid = x + velocity(x, k/8)/16
        x = x + velocity(mid, (k+.5)/8)/8
    x = x * w[p+"target_std"] + w[p+"target_mean"]
    x[-1] = x[-1].clamp(2.4, 7.2)
    return x


if __name__ == "__main__":
    for mask in (True, False):
        y = semantic(mask)
        print("masked", mask, "CLS", y[0, :6].tolist(), "phone", y[4, :6].tolist())
        if mask:
            z = flow(y[0])
            print("flow", z[:6].tolist(), "rate", z[-1].item())
