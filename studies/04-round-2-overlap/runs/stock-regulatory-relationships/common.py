"""Shared, read-only CPU instruments. Archive paths are data, never Python paths."""
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
SPLIT = HERE.parent / "silent-coordinate-normalization-split"
sys.path.insert(0, str(SPLIT))
from replay import (ROOT, L, WORDS, CORNERS, COORDS, EDGES, split, matched_cases,
                    rms, gelu, roundbf, bf, read, sha, describe, Recorder)

def ranks(x):
    """One-based ascending midranks, including exact ties in learned gains."""
    _, inv, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts-1)/2)[inv]

def descending(x, j):
    return float(x.size + 1 - ranks(x)[j])

def length(x):
    return np.linalg.norm(x, axis=-1)

def compare(a, b):
    """Compare finite vectors. A zero reference has no direction or ratio."""
    a, b = np.ravel(a), np.ravel(b)
    aa, bb, ab = float(a@a), float(b@b), float(a@b)
    return dict(old_l2=aa**.5, new_l2=bb**.5,
                ratio=(bb/aa)**.5 if aa else None,
                cosine=ab/(aa*bb)**.5 if aa and bb else None,
                along=ab/aa if aa else None,
                nonparallel_over_old=float(np.linalg.norm(b-(ab/aa)*a))/aa**.5 if aa else None)

class Pack:
    def __init__(self, reader):
        sys.path.insert(0, str(reader.resolve()))
        from gguf import GGUFReader
        dec = read(HERE/"declaration.json")
        self.path = ROOT/dec["inputs"][-1]
        self.gg = GGUFReader(str(self.path), "r")
        self.ts = {t.name:t for t in self.gg.tensors}
        self.width = int(self.field("gemma4.embedding_length"))
        self.n = int(self.field("gemma4.block_count"))
        self.heads = int(self.field("gemma4.attention.head_count"))
        self.eps = float(self.field("gemma4.attention.layer_norm_rms_epsilon"))
    def field(self, key):
        return self.gg.fields[key].contents()
    def bits(self, key):
        t = self.ts[key]
        assert t.tensor_type.name == "BF16", key
        return t.data.view("<u2")
    def gain(self, key):
        t = self.ts[key]
        assert t.tensor_type.name == "F32", key
        return t.data.astype(np.float64)
    def wt(self, i, key):
        return self.bits(f"blk.{i}.{key}.weight")
    def g(self, i, key):
        return self.gain(f"blk.{i}.{key}.weight")

class Panel:
    def __init__(self, raw):
        self.cases, self.receipts, self.suffix = matched_cases(raw)
        self.ids = [c for c, _, _ in self.cases]
        self.h, self.y = np.stack([a[-1] for _, a, _ in self.cases]).astype(np.float64).transpose(1,0,2)
        self.b = self.y - self.h
        ids = [int(seq[-1]) for _,_,seq in self.cases]
        assert len(set(ids)) == 1
        self.last_id = ids[0]
    def edges(self):
        for k, w in enumerate(WORDS):
            for label, (a,b) in EDGES.items():
                yield w+"/"+label, k*len(CORNERS)+a, k*len(CORNERS)+b
