"""Proposed post-bank diagnostics, version 1. No launch, generation or fitting-panel loader."""
from dataclasses import dataclass
import hashlib
from typing import Mapping

import numpy as np
import torch

from pipeline.weight_edit.a2 import from_bf16, to_bf16
from pipeline.weight_edit.gemma4_trace_graph import apply_rope, rms_norm


@dataclass(frozen=True)
class ArchitectureSpec:
    layers: int
    width: int
    heads: int
    key_heads: int
    head_width: int
    head_width_windowed: int
    layers_sharing_keys: int
    windowed: tuple[bool, ...]
    norm_eps: float

    @classmethod
    def from_record(cls, record: Mapping):
        args = {k:record[k] for k in cls.__annotations__}
        args["windowed"] = tuple(args["windowed"])
        return cls(**args)

    def hub(self):
        start = self.layers - self.layers_sharing_keys
        if not 2 <= start <= 23 or not 25 < self.layers == len(self.windowed) or self.key_heads != 1:
            raise ValueError("not the shared single-KV architecture")
        result = {}
        for layer in (23, 24, 25):
            local = self.windowed[layer]
            bank = start - (2 if local else 1)
            if self.windowed[bank] != local:
                raise ValueError("KV producer type differs")
            d = self.head_width_windowed if local else self.head_width
            result[layer] = HeadBlock(self.heads, d, self.width, bank)
        if [(b.shape,b.bank) for b in result.values()] != [
                ((2048,1536),13), ((4096,1536),14), ((2048,1536),13)] or self.heads != 8:
            raise ValueError("unregistered receiver geometry")
        return result


@dataclass(frozen=True)
class HeadBlock:
    heads: int
    d: int
    width: int
    bank: int

    @property
    def shape(self):
        return (self.heads*self.d,self.width)


def split_grouped_families(templates, squares, n_folds=2):
    """Connected components of two incidence relations, not parity of examples."""
    if len(templates) != len(squares) or n_folds < 2:
        raise ValueError("invalid grouping")
    parent = list(range(len(templates)))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for keys in (templates,squares):
        seen = {}
        for i,key in enumerate(keys):
            parent[root(i)] = root(seen.setdefault(key,i))
    groups = {}
    for i in range(len(parent)):
        groups.setdefault(root(i),[]).append(i)
    if len(groups) < n_folds:
        raise ValueError("no disjoint partition")
    bins = [[] for _ in range(n_folds)]
    for group in sorted(groups.values(),key=len,reverse=True):
        min(bins,key=len).extend(group)
    all_rows = np.arange(len(parent))
    for fold in bins:
        yield np.setdiff1d(all_rows,fold), np.array(sorted(fold))


# Preserve the original diagnostic API.
grouped_folds = split_grouped_families


def finite(*values):
    if not all(np.isfinite(x).all() for x in values):
        raise ValueError("non-finite observation")


def balanced_fit(rows, signs, train):
    """Fold-local centroid, oriented contrast and equal-class feature Gram."""
    x = np.asarray(rows,dtype=float)[train]
    y = np.asarray(signs)[train]
    finite(x,y)
    if set(y) != {-1,1}:
        raise ValueError("both orientations required in training")
    pos,neg = x[y==1],x[y==-1]
    a,b = pos.mean(0),neg.mean(0)
    if np.linalg.norm(a-b) == 0:
        raise ValueError("unidentified class contrast")
    center = (a+b)/2
    gram = sum((g-center).T @ (g-center)/(2*len(g)) for g in (pos,neg))
    scale = gram.trace()/gram.shape[0]
    if scale <= 0:
        raise ValueError("degenerate Gram")
    return center,(a-b)/2,gram/scale,scale


def regularized_action(base, proposal, fit, covariance, tau, dose, mode):
    """V1 right-action solve at a supplied dose; base is the installed BF16 matrix."""
    if mode not in ("zero","retain") or tau <= 0:
        raise ValueError("invalid extension")
    w,p,x,sigma = [np.asarray(a,dtype=float) for a in (base,proposal,fit,covariance)]
    finite(w,p,x,sigma,tau,dose)
    if w.shape != p.shape or x.shape[1] != p.shape[1] or not len(x):
        raise ValueError("shape mismatch")
    if not np.array_equal(w,from_bf16(to_bf16(w))):
        raise ValueError("base not BF16")
    gram = x.T @ x / len(x)
    d = gram.shape[0]
    if sigma.shape != gram.shape:
        raise ValueError("invalid covariance shape")
    # Allow only roundoff relative to the covariance's own scale.
    tol = d * np.finfo(sigma.dtype).eps * np.linalg.norm(sigma, ord=np.inf)
    if np.max(np.abs(sigma-sigma.T)) > tol:
        raise ValueError("asymmetric covariance")
    sigma = (sigma+sigma.T)/2
    if np.linalg.eigvalsh(sigma)[0] < -tol:
        raise ValueError("indefinite covariance")
    s = max(gram.trace()/d,1e-12)
    beta = s/max(sigma.trace()/d,1e-12)
    ridge = tau*s
    m = gram + beta*sigma + ridge*np.eye(d)
    rhs = p @ gram
    zero = np.linalg.solve(m.T,rhs.T).T
    extension = np.linalg.solve(m.T,(ridge*p).T).T
    delta = dose*(zero if mode == "zero" else zero+extension)
    bits = to_bf16(w+delta)
    actual = from_bf16(bits)-w
    finite(actual,delta)
    target = dose*p
    return dict(bits=bits, delta=delta, extension=extension,
                pre=float(np.linalg.norm((delta-target) @ x.T)),
                post=float(np.linalg.norm((actual-target) @ x.T)),
                rounding=float(np.linalg.norm(actual-delta)),
                changed=int(np.count_nonzero(bits != to_bf16(w))))


def classify_iterative_stop(*, control, closer, resolved, improved_over_initial,
                            improved_over_best, changed, stale, exhausted=False):
    """Stale counts consecutive misses through this step; a new best resets it.
    Exhaustion describes historical fixed-dose comparisons only, not a training limit.
    """
    if control != 0 or changed < 0 or stale < 0:
        raise ValueError("invalid control or counters")
    if improved_over_best and not improved_over_initial:
        raise ValueError("best must include the initial observation")
    if closer and resolved and improved_over_initial:
        return "wrong_trace_approximated_correct_trace"
    if not changed:
        return "weights_reached_fixed_point_toward_correct_trace"
    if not improved_over_best and stale >= 2:
        return "wrong_trace_stopped_getting_closer_to_correct_trace"
    return "step_budget_exhausted" if exhausted else "continuing_toward_correct_trace"


def audit_installed(prefixes, stock, installed, upstream):
    """Read back all named quantities for every declared identical prefix, including a positive control."""
    fields = ("13k","13v","14k","14v","0a")
    ids = tuple(prefixes)
    if not ids or len(set(ids)) != len(ids) or not all(isinstance(i,bytes) for i in ids):
        raise ValueError("need distinct serialized prefixes")
    hasher = hashlib.sha256()
    errors = {k:dict(bits=0,max_abs=0.) for k in fields}
    controls = {k:0 for k in fields}
    for key in ids:
        hasher.update(len(key).to_bytes(8,"little")+key)
        captures = []
        for readback in (stock,installed,upstream):
            data = readback(key)
            if set(data) != set(fields):
                raise ValueError("incomplete readback")
            captures.append({k:np.array(data[k],copy=True,order="C") for k in fields})
        for field in fields:
            a,b,c = (r[field] for r in captures)
            if (not a.size or a.dtype.kind != "f" or not a.dtype == b.dtype == c.dtype
                    or not a.shape == b.shape == c.shape):
                raise ValueError("readback shape or floating format")
            finite(a,b,c)
            bits = np.bitwise_xor(a.ravel().view("u1"),b.ravel().view("u1"))
            errors[field]["bits"] += int(np.unpackbits(bits).sum())
            errors[field]["max_abs"] = max(errors[field]["max_abs"],float(np.max(abs(a.astype(float)-b))))
            controls[field] += int(a.tobytes() != c.tobytes())
    if not any(controls[k] for k in fields[:-1]):
        raise ValueError("upstream edit did not register")
    return dict(n=len(ids),prefix_sha256=hasher.hexdigest(),fields=errors,positive=controls,
                ok=not any(e["bits"] for e in errors.values()))


def check_so(r, d):
    finite(r)
    if (r.shape != (d,d) or not np.allclose(r.T @ r,np.eye(d),rtol=0,atol=1e-9)
            or np.linalg.slogdet(r)[0] != 1):
        raise ValueError("not a proper orthogonal transformation")


def cayley(skew):
    a = np.asarray(skew,dtype=float)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or not np.allclose(a,-a.T):
        raise ValueError("skew generator required")
    eye = np.eye(len(a))
    rotation = np.linalg.solve(eye-a,eye+a)
    check_so(rotation,len(a))
    return rotation


@dataclass(frozen=True)
class RotationPlan:
    layer: int
    head: int
    rank: int
    rotation: np.ndarray
    side: str = "left"
    frame: str = "pre_norm_pre_rope"

    def install_proposal(self, architecture, weight):
        block = architecture.hub()[self.layer]
        if (not 0 <= self.head < block.heads or self.frame != "pre_norm_pre_rope"
                or self.side != "left" or weight.shape != block.shape or self.rank != block.d):
            raise ValueError("unidentified or mistyped rotation")
        finite(weight)
        original = to_bf16(weight)
        if not np.array_equal(weight,from_bf16(original)):
            raise ValueError("expected BF16 source")
        check_so(self.rotation,block.d)
        section = slice(self.head*block.d,(self.head+1)*block.d)
        bits = original.copy()
        bits[section] = to_bf16(self.rotation @ weight[section])
        finite(from_bf16(bits[section]))
        if (not np.array_equal(bits[:section.start],original[:section.start]) or
                not np.array_equal(bits[section.stop:],original[section.stop:])):
            raise ValueError("outside-head BF16 bits changed")
        return {f"blk.{self.layer}.attn_q.weight":bits}


def procrustes(architecture, layer, head, source, target):
    """Fit per-head left rotation to row observations; diagnostic only if rank deficient."""
    block = architecture.hub()[layer]
    x,y = np.asarray(source,dtype=float),np.asarray(target,dtype=float)
    finite(x,y)
    if (not 0 <= head < block.heads or x.shape != y.shape or x.ndim != 2
            or not len(x) or x.shape[1] != block.d):
        raise ValueError("wrong head geometry")
    cross = y.T @ x
    rank = int(np.linalg.matrix_rank(cross))
    u,_,vt = np.linalg.svd(cross)
    u[:,-1] *= np.linalg.slogdet(u @ vt)[0]
    r = u @ vt
    check_so(r,block.d)
    return RotationPlan(layer,head,rank,r)


def commutators(r, x, gain, eps, cos, sin):
    """Measure frame changes, not just orthogonal raw-vector norm invariance."""
    check_so(r,x.shape[-1])
    finite(x,gain,eps,cos,sin)
    if eps <= 0:
        raise ValueError("positive epsilon required")
    def norm(a):
        return rms_norm(torch.as_tensor(a),torch.as_tensor(gain),eps).numpy()
    def rope(a):
        return apply_rope(torch.as_tensor(a),torch.as_tensor(cos),torch.as_tensor(sin)).numpy()
    def rounded(a):
        return from_bf16(to_bf16(a))
    return {name:float(np.linalg.norm(op(x @ r.T)-op(x) @ r.T))
            for name,op in (("rms_gain",norm),("rope",rope),("bf16",rounded))}


def fit_task_gram(factors, contrasts, tasks, targets, train, ridge):
    """Fold-local dual solve for sum_t C[(G Gᵀ) ⊙ (X M⁻¹ Xᵀ)]Cᵀ.

    Each factor pair contains observation-major upstream sensitivity and incoming
    activation. Contrasts combine observations into task rows (identity for deficits,
    +1/−1 for paired preservation). No factor may occur on both sides of a split.
    Unlike the historical all-row scaling, covariance and block traces here see only
    the indicated training rows. Input axes/targets must also be refitted per fold.
    """
    c = np.asarray(contrasts,dtype=float)
    task = np.asarray(tasks)
    y = np.asarray(targets,dtype=float)
    idx = np.asarray(train,dtype=int)
    finite(c,y,ridge)
    if (not factors or c.ndim != 2 or task.shape != y.shape or y.shape != (len(c),)
            or not len(idx) or len(np.unique(idx)) != len(idx)
            or idx.min() < 0 or idx.max() >= len(c) or ridge <= 0):
        raise ValueError("invalid task system")
    held = np.setdiff1d(np.arange(len(c)),idx)
    used = np.any(c[idx] != 0,axis=0)
    if np.any(c[held][:,used]) or not np.all(c.any(axis=1)):
        raise ValueError("shared observation or empty contrast")
    kernel = np.zeros((c.shape[1],c.shape[1]))
    whitened = {}
    for name,(g,x) in factors.items():
        g,x = np.asarray(g,dtype=float),np.asarray(x,dtype=float)
        finite(g,x)
        if x.ndim != 2 or g.ndim != 2 or not len(x) == len(g) == len(kernel):
            raise ValueError("factor shape")
        cov = x[used].T @ x[used] / used.sum()
        scale = np.trace(cov)/len(cov)
        if scale <= 0:
            raise ValueError("rank-zero inputs")
        xt = np.linalg.solve(cov+ridge*scale*np.eye(len(cov)),x.T).T
        kernel += (g @ g.T)*(x @ xt.T)
        whitened[name] = (g,xt)
    raw = c @ kernel @ c.T
    scales = {}
    for k in np.unique(task):
        group = idx[task[idx]==k]
        if not len(group) or not (s:=raw.diagonal()[group].mean()) > 0:
            raise ValueError("unsupported training task")
        scales[k] = float(s)
    d = np.array([scales[k]**-.5 for k in task])
    balanced = (d[:,None]*raw)*d[None,:]
    fit = balanced[np.ix_(idx,idx)]
    alpha = np.linalg.solve(fit+ridge*fit.trace()*np.eye(len(idx)),d[idx]*y[idx])
    weights = c[idx].T @ (d[idx]*alpha)
    delta = {name:(g[used]*weights[used,None]).T @ xt[used] for name,(g,xt) in whitened.items()}
    return dict(delta=delta, scales=scales, prediction=balanced[:,idx] @ alpha / d)


def rotation_diagnostics(plan, architecture, weight):
    """Compare exact head geometry to the realized proposal; not proof of a disk install."""
    block = architecture.hub()[plan.layer]
    source = np.asarray(weight,dtype=float)
    bits, = plan.install_proposal(architecture,source).values()
    section = slice(plan.head*block.d,(plan.head+1)*block.d)
    w = source[section]
    expected = plan.rotation @ w
    actual = from_bf16(bits[section]).astype(float)
    restored = to_bf16(plan.rotation.T @ actual)
    return dict(determinant=float(np.linalg.det(plan.rotation)),
                orthogonality=float(np.linalg.norm(plan.rotation.T@plan.rotation-np.eye(block.d))),
                rounding=float(np.linalg.norm(actual-expected)),
                spectrum_drift=float(np.linalg.norm(np.linalg.svd(actual,compute_uv=False)
                                                   -np.linalg.svd(w,compute_uv=False))),
                changed=int(np.count_nonzero(bits[section]!=to_bf16(w))),
                reverse_changed=int(np.count_nonzero(restored!=to_bf16(w))))
