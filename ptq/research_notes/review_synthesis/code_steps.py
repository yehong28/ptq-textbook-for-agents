"""A small CPU probe of single-step scores and their composition, using cached GPT-2.

Run from the workspace root. Requires PyTorch, Node with js-tiktoken, and local
gpt2/model.safetensors. No downloads. Only attention and MLP output projections
are quantized. This is a reconstruction experiment, not a QAT implementation.
"""
import argparse
import csv
import hashlib
import json
import mmap
from pathlib import Path
import subprocess

import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parent
ESSAYS = Path("ptq/codebases/omniserve/eval/needle/PaulGrahamEssays")
FILES = [OUT / "negative_directions.md", OUT / "quantization_setbacks.md",
         ESSAYS / "worked.txt", ESSAYS / "popular.txt"]
SETS = ["calibration", "heldout_ptq", "heldout_essay", "fresh_essay"]
VARIANTS = ["rtn", "first_1", "exact_1", "first_8", "exact_8", "refresh_8",
            "refresh_first_8", "shortlist_32", "same_count"]
GPTQ_VARIANTS = ["gptq", "exact_1", "exact_8", "refresh_8", "shortlist_32", "same_count"]


def inputs():
    program = """
    const fs = require('fs')
    let lib
    try { lib = require('js-tiktoken') }
    catch { lib = require('./tmp/ptq-index-audit/node_modules/js-tiktoken') }
    const enc = lib.getEncoding('gpt2')
    const ids = process.argv.slice(1).map(file =>
      enc.encode(fs.readFileSync(file, 'utf8').replace(/\\r\\n/g, '\\n')).slice(0, 8*129))
    console.log(JSON.stringify(ids))
    """
    ids = json.loads(subprocess.check_output(["node", "-e", program, *map(str, FILES)]))
    x = torch.tensor(ids, dtype=torch.long).view(len(SETS), 8, 129)
    for label, data in zip(SETS, x):
        print(label, "token SHA-256", hashlib.sha256(data.numpy().tobytes()).hexdigest())
    return x


def weights(path):
    if path is None:
        path = next((Path.home()/".cache/huggingface/hub/models--gpt2/snapshots").glob("*/model.safetensors"))
    print("Checkpoint", path.parent.name)
    with path.open("rb") as f:
        n = int.from_bytes(f.read(8), "little")
        header = json.loads(f.read(n))
        buf = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_COPY)
    out = {}
    for name, t in header.items():
        if name == "__metadata__" or name.endswith(".attn.bias"):
            continue
        assert t["dtype"] == "F32"
        a, b = t["data_offsets"]
        out[name] = torch.frombuffer(buf, dtype=torch.float32, offset=8+n+a, count=(b-a)//4).view(*t["shape"])
    return out


def gpt2(tokens, w, changes=None, capture=None):
    def norm(x, name):
        return F.layer_norm(x, (768,), w[name + ".weight"], w[name + ".bias"], 1e-5)

    def linear(x, name):
        if capture is not None and name.endswith("c_proj"):
            capture[name] = x.flatten(0, 1)
        mat = w[name + ".weight"] if changes is None or name not in changes else changes[name]
        return x @ mat + w[name + ".bias"]

    x = w["wte.weight"][tokens] + w["wpe.weight"][:tokens.size(1)]
    for layer in range(12):
        name = f"h.{layer}."
        qkv = linear(norm(x, name+"ln_1"), name+"attn.c_attn")
        q,k,v = [a.reshape(*a.shape[:2], 12, 64).transpose(1,2) for a in qkv.chunk(3, -1)]
        a = F.scaled_dot_product_attention(q,k,v,is_causal=True)
        x = x + linear(a.transpose(1,2).reshape_as(x), name+"attn.c_proj")
        m = linear(norm(x, name+"ln_2"), name+"mlp.c_fc")
        x = x + linear(F.gelu(m, approximate="tanh"), name+"mlp.c_proj")
    return norm(x, "ln_f").flatten(0, 1)


def evaluate(ids, w, changes, capture=None):
    h = gpt2(ids[:,:-1], w, changes, capture)
    labels = ids[:,1:].reshape(-1)
    pieces = []
    for x,y in zip(h.split(128), labels.split(128)):
        pieces.append(F.cross_entropy(x @ w["wte.weight"].T, y, reduction="none").mean().item())
    return pieces


def compensate(rows, gram, offset, step, high):
    """GPTQ column compensation with static min/max grids, natural order, 1% damping."""
    h = gram.clone()
    h.diagonal().add_(0.01*h.diagonal().mean())
    inv = torch.cholesky_inverse(torch.linalg.cholesky(h))
    factor = torch.linalg.cholesky(inv, upper=True)
    pending = rows.clone()
    codes = torch.empty_like(rows)
    for j in range(0, rows.shape[1], 128):
        part = pending[:,j:j+128].T.contiguous()
        errors = torch.empty_like(part)
        low = offset[:,j//128,0]
        width = step[:,j//128,0]
        for k in range(128):
            col = j+k
            codes[:,col] = ((part[k]-low)/width).round().clamp(0,high)
            errors[k] = (part[k]-(low+width*codes[:,col])) / factor[col,col]
            part[k+1:].addr_(factor[col,col+1:j+128],errors[k],alpha=-1)
        if j+128 < rows.shape[1]:
            pending[:,j+128:].addmm_(errors.T,factor[j:j+128,j+128:],alpha=-1)
    return codes


def candidates(w, x, bits, gptq):
    # Work in [output, input] order. Each group shares its min and spacing.
    rows = w.t().contiguous()
    groups = rows.view(len(rows), -1, 128)
    high = 2**bits - 1
    offset = groups.amin(-1, keepdim=True)
    step = ((groups.amax(-1, keepdim=True)-offset) / high).clamp_min(1e-12)
    gram = (x.T @ x) / len(x)
    if gptq:
        codes = compensate(rows, gram, offset, step, high).view_as(groups)
    else:
        codes = ((groups-offset)/step).round().clamp(0, high)
    base = (offset + step*codes).view_as(rows)
    codes = codes.view_as(rows)
    step = step.expand_as(groups).reshape_as(rows)
    grad = (base-rows) @ gram
    cost = step.square() * gram.diagonal() / 2
    idx = torch.arange(len(rows))

    def scores(g, exact):
        delta = -g.sign() * step
        valid = ((delta>0) & (codes<high)) | ((delta<0) & (codes>0))
        gain = -g*delta
        if exact:
            gain -= cost
        return gain.masked_fill_(~valid, -torch.inf), delta

    def batch(exact):
        gain, delta = scores(grad, exact)
        values, loc = gain.topk(8, dim=1)
        updates = delta.gather(1,loc) * (values>0)
        for k in [1,8]:
            moved = base.clone().scatter_add_(1,loc[:,:k],updates[:,:k])
            yield moved

    def refresh(exact):
        g = grad.clone()
        moved = base.clone()
        used = torch.zeros_like(base, dtype=torch.bool)
        for _ in range(8):
            gain,delta = scores(g, exact)
            values,loc = gain.masked_fill_(used, -torch.inf).max(1)
            d = delta[idx,loc] * (values>0)
            moved[idx,loc] += d
            used[idx,loc] = True
            g += d[:,None]*gram.index_select(0,loc)
        return moved

    def shortlist():
        # Keep 32 proposed edits (including their signs). Update only those
        # scores after each change, using the cross term d_i*d_j*Gram[i,j].
        gain,delta = scores(grad, True)
        val,cols = gain.topk(32, dim=1)
        d = delta.gather(1,cols)
        selected = torch.zeros_like(d)
        for _ in range(8):
            best,loc = val.max(1)
            edit = d[idx,loc] * (best>0)
            selected[idx,loc] = edit
            val -= d * edit[:,None] * gram[cols[idx,loc,None],cols]
            val[idx,loc] = -torch.inf
        num = (selected!=0).sum(1)
        # Give the stale ranking the identical number of changes in each row.
        control = d * (torch.arange(32)[None,:] < num[:,None])
        return (base.clone().scatter_add_(1,cols,selected),
                base.clone().scatter_add_(1,cols,control))

    # Verify the exact singleton identity by direct output reconstruction.
    gain, delta = scores(grad, True)
    col = gain.argmax(1)
    y = ((base-rows) @ x.T)
    new_y = y + delta[idx,col,None] * x.T.index_select(0,col)
    actual = ((y-new_y)*(y+new_y)).mean(1)/2
    assert torch.allclose(actual, gain[idx,col], rtol=2e-3, atol=2e-6)
    e1,e8 = batch(True)
    short,matched = shortlist()
    assert torch.equal((short!=base).sum(1), (matched!=base).sum(1))
    greedy = refresh(True)
    one_mse = ((e1-rows)@x.T).square().mean(1)
    for updated in [short,greedy]:
        assert (((updated-rows)@x.T).square().mean(1) <= one_mse*1.0001 + 1e-7).all()
    if gptq:
        labels,mats = GPTQ_VARIANTS, [base, e1, e8, greedy, short, matched]
    else:
        f1,f8 = batch(False)
        labels,mats = VARIANTS, [base, f1, e1, f8, e8, greedy, refresh(False), short, matched]
    for label,mat in zip(labels, mats, strict=True):
        counts = (mat!=base).sum(1)
        assert counts.max() <= (1 if label.endswith("_1") else 8)
        assert (((mat-base)/step).abs() < 1.001).all()
        yield label, mat.T.contiguous(), counts.float().mean().item()


def write(name, data):
    with (OUT / name).open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=data[0].keys())
        writer.writeheader()
        writer.writerows(data)


@torch.no_grad()
def run():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gptq", action="store_true")
    parser.add_argument("--checkpoint", type=Path)
    args = parser.parse_args()
    torch.set_num_threads(4)
    ids,w = inputs(),weights(args.checkpoint)
    local, whole = [], []
    cached = [{} for _ in SETS]

    def measure(bits, variant, changes, capture=False):
        for s in range(0 if capture else 1, len(SETS)):
            nll = evaluate(ids[s],w,changes,cached[s] if capture else None)
            assert all(0 < v < 100 for v in nll)
            print(bits, variant, SETS[s], round(sum(nll)/len(nll),5), flush=True)
            for j, loss in enumerate(nll):
                whole.append(dict(bits=bits,policy=variant,split=SETS[s],window=j,nll=loss))

    measure(32, "fp32", {}, True)
    assert len(cached[0])==24
    for bits in [2,4]:
        collection = {label:{} for label in (GPTQ_VARIANTS if args.gptq else VARIANTS)}
        for name, x in cached[0].items():
            weight = w[name+".weight"]
            for label,mat,edits in candidates(weight,x,bits,args.gptq):
                collection[label][name] = mat
                for split,cache in zip(SETS,cached):
                    mse = (cache[name] @ (mat-weight)).square().mean().item()
                    local.append(dict(bits=bits,projection=name,policy=label,split=split,
                                      mean_edits_per_row=edits,output_mse=mse))
        for label,changes in collection.items():
            measure(bits,label,changes)
        del collection
    prefix = "code_steps_gptq" if args.gptq else "code_steps"
    write(prefix+"_layers.csv",local)
    write(prefix+"_nll.csv",whole)


if __name__ == "__main__":
    run()
