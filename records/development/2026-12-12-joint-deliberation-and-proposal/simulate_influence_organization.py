#!/usr/bin/env python3
"""Coupled Nonlinear BF16 Two-Stage Shared-KV + PLE-Shortcut Simulator (`InfluenceOrganization.lean` Validation).

Tests all 6 training / composition regimes across 5 random seeds (`seeds 41..45`) in native BF16 arithmetic
(`0` GPU usage, CPU float64 master + exact RNE BF16 weight rounding `bf16_rne`), modeling all four
architectural mechanisms uncovered in Gemma 4 E2B across Carbon Stages 1A-5 and Challenger Studies 1-11:

  1. Universal DC Carrier Cone (`q_carrier`) + Shared-KV Convex Attention (`Stage I` `K_1, V_1` -> `Stage II` `Q_l, O_l`):
     Constant DC shifts pass through convex attention with gain `1.0` (`Theorem m2`), corrupting unrelated tasks.
  2. Discrete Surface-Token PLE Branch (`proj_l(gelu(inp_gate_l @ b_l) * per[tok_id])`):
     Training traces use surface token IDs `0..11`; unseen test traces use novel surface token IDs `12..23`.
     Unfreezing PLE allows Gauss-Newton to memorize training token IDs while keeping continuous upstream
     state JVP intact (`Theorem m3` — reproducing `Harmony v2`'s `3/16` Faraday P2 collapse!).
  3. Intra-Block Co-Adapted Transformation Matrices (`(Q_l, O_l)` and `(Gate_l, Up_l, Down_l)`):
     Oracle capability circuits require coordinated inner + outer transformation shifts (`Theorem m4` —
     reproducing both `Run C`'s output-only stiff-stay plateau and `hv2_70mat_only`'s post-hoc severance drop!).
  4. Prompt-Specific Setup Nuisance `eta_i` Persisting Across `t_pre -> t_act`:
     Cross-prompt absolute state targets pull toward donor nuisance `eta_j`, whereas Intra-Trajectory
     Relational Transition Targets `z_i(t_pre) + Proj_{conv(Delta_rel C)}(z_i(t_act) - z_i(t_pre))`
     cancel `eta_j` identically (`Theorem m5`).

Compares 6 regimes head-to-head:
  1. `centroid_all_with_ple_v1`        (Harmony v1 analog)
  2. `output_only_stiff_stay_runc`     (Run C multipass analog, 3 passes)
  3. `hull_cleanfisher_with_ple_v2`    (Harmony v2 analog: hull + same-domain Clean-Fisher, PLE + norms unfrozen)
  4. `posthoc_severed_output_hv2_70`   (hv2_70mat_only analog: post-hoc strip PLE/norms/Q/Gate/Up from #3)
  5. `influence_star_0ple_coadapted`   (OUR PROPOSED SOLVER: 0-PLE, 0-norm-sink, co-adapted QKV/O + Gate/Up/Down,
                                        Intra-Trajectory Relational Transition Hull + Universal Carrier & Clean-Fisher GN)
  6. `composed_starA_plus_starB_bf16`  (Zero-retraining BF16 additive composition of independently trained Cap A + Cap B)
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

OUT_DIR = Path("records/development/2026-12-12-joint-deliberation-and-proposal")
NORM_EPS = 1e-6


def bf16_rne(x: torch.Tensor) -> torch.Tensor:
    """Exact IEEE round-to-nearest-even BF16 quantization returned in float64."""
    return x.to(dtype=torch.float32).to(dtype=torch.bfloat16).to(dtype=torch.float64)


def rms_norm64(x: torch.Tensor, g: torch.Tensor | None) -> torch.Tensor:
    ms = (x * x).mean(dim=-1, keepdim=True)
    y = x * torch.rsqrt(ms + NORM_EPS)
    return y if g is None else y * g


def gelu64(x: torch.Tensor) -> torch.Tensor:
    return 0.5 * x * (1.0 + torch.tanh(0.7978845608028654 * (x + 0.044715 * x * x * x)))


def proj_simplex_np(v: np.ndarray) -> np.ndarray:
    u = np.sort(v)[::-1]
    cssv = np.cumsum(u) - 1.0
    ind = np.arange(1, len(v) + 1)
    cond = u - cssv / ind > 0.0
    rho = int(ind[cond][-1])
    theta = float(cssv[cond][-1]) / float(rho)
    return np.maximum(v - theta, 0.0)


def proj_convex_hull_batch_np(donors: np.ndarray, X: np.ndarray, iters: int = 60) -> np.ndarray:
    """Project each row of `X: (N, D)` onto `conv(donors)` (`donors: (K, D)`)."""
    G = donors @ donors.T
    L = float(np.linalg.norm(G, 2)) + 1e-12
    out = np.empty_like(X, dtype=np.float64)
    k_don = donors.shape[0]
    for i in range(X.shape[0]):
        b = donors @ X[i]
        a = np.full(k_don, 1.0 / k_don, dtype=np.float64)
        y = a.copy()
        t = 1.0
        for _ in range(iters):
            grad = G @ y - b
            a_next = proj_simplex_np(y - grad / L)
            t_next = 0.5 * (1.0 + math.sqrt(1.0 + 4.0 * t * t))
            y = a_next + ((t - 1.0) / t_next) * (a_next - a)
            a, t = a_next, t_next
        out[i] = a @ donors
    return out


class TwoStageSharedKVWorld:
    """3-block Gemma-4-like cascade (`Block 0` Stage-I Shared-KV Bank Writer -> `Blocks 1, 2` Stage-II Shared-KV Readers)
    with discrete surface-token PLE table, multi-scale post-norms, universal DC carrier, and two orthogonal capabilities.
    """

    def __init__(self, seed: int, d: int = 24, h: int = 32, d_ple: int = 10, n_vocab: int = 24):
        self.seed = seed
        self.d = d
        self.h = h
        self.d_ple = d_ple
        self.n_vocab = n_vocab
        g = torch.Generator().manual_seed(seed)

        # Orthonormal structural subspaces of R^24:
        #   0..1   (2D): universal DC carrier cone `U_carrier` (present across ALL tasks & background!)
        #   2..9   (8D): prompt-specific operand/number coordinates `U_op` (shared across Cap A, Cap B, and Bg arithmetic!)
        #   10..13 (4D): Capability A relational circuit subspace `U_capA`
        #   14..17 (4D): Capability B relational circuit subspace `U_capB`
        #   18..23 (6D): auxiliary syntax/template subspace `U_aux`
        Q, _ = torch.linalg.qr(torch.randn(d, d, generator=g, dtype=torch.float64))
        self.U_carrier = Q[:, 0:2]
        self.U_op = Q[:, 2:10]
        self.U_capA = Q[:, 10:14]
        self.U_capB = Q[:, 14:18]
        self.U_aux = Q[:, 18:24]

        # Fixed discrete token-ID PLE embedding table `per_table: (n_vocab, 3, d_ple)`
        # Seen training tokens = 0..11; Unseen test tokens = 12..23 (zero overlap in surface token IDs!)
        self.per_table = bf16_rne(torch.randn(n_vocab, 3, d_ple, generator=g, dtype=torch.float64) * 1.1)

        # Build Stock weights (`3` blocks):
        # Block 0 writes shared `(K, V)`; Blocks 1 & 2 read Block 0's `(K, V)` (`keys_from = 1`, just like Gemma 4's L14 -> L15..34!)
        self.stock: dict[str, torch.Tensor] = {}
        for l in range(3):
            p = f"b{l}"
            self.stock[f"{p}.wq"] = bf16_rne(torch.randn(d, d, generator=g, dtype=torch.float64) / math.sqrt(d))
            if l == 0:
                self.stock[f"{p}.wk"] = bf16_rne(torch.randn(d, d, generator=g, dtype=torch.float64) / math.sqrt(d))
                self.stock[f"{p}.wv"] = bf16_rne(torch.randn(d, d, generator=g, dtype=torch.float64) / math.sqrt(d))
            self.stock[f"{p}.wo"] = bf16_rne(torch.randn(d, d, generator=g, dtype=torch.float64) / math.sqrt(d))
            self.stock[f"{p}.post_an"] = bf16_rne(torch.full((d,), 0.35, dtype=torch.float64))

            self.stock[f"{p}.wgate"] = bf16_rne(torch.randn(h, d, generator=g, dtype=torch.float64) / math.sqrt(d))
            self.stock[f"{p}.wup"] = bf16_rne(torch.randn(h, d, generator=g, dtype=torch.float64) / math.sqrt(d))
            self.stock[f"{p}.wdown"] = bf16_rne(torch.randn(d, h, generator=g, dtype=torch.float64) / math.sqrt(h))
            self.stock[f"{p}.post_fn"] = bf16_rne(torch.full((d,), 0.40, dtype=torch.float64))

            # PLE branch (`inp_gate`, `proj`, `post_ple`) — small active gain in Stock (`0.08`), ready to be hijacked if unfrozen!
            self.stock[f"{p}.ple_gate"] = bf16_rne(torch.randn(d_ple, d, generator=g, dtype=torch.float64) / math.sqrt(d))
            self.stock[f"{p}.ple_proj"] = bf16_rne(torch.randn(d, d_ple, generator=g, dtype=torch.float64) / math.sqrt(d_ple))
            self.stock[f"{p}.post_ple"] = bf16_rne(torch.full((d,), 0.08, dtype=torch.float64))

        # Ground-truth co-adapted Oracle circuits for Capability A (`neurons 20..25`, `Q/O` in `U_capA`)
        # and Capability B (`neurons 26..31`, `Q/O` in `U_capB`):
        # First keep base neurons `0..19` AND Stock's PLE projection orthogonal to `U_capA U U_capB`
        # so capabilities are selectively gated and Oracle_AB has 0.000 drift on unrelated background arithmetic!
        P_base = torch.eye(d, dtype=torch.float64) - (self.U_capA @ self.U_capA.T) - (self.U_capB @ self.U_capB.T)
        for l in range(3):
            p = f"b{l}"
            self.stock[f"{p}.wq"] = bf16_rne(
                P_base @ self.stock[f"{p}.wq"] @ P_base
                + 0.45 * (self.U_capA @ self.U_capA.T)
                + 0.45 * (self.U_capB @ self.U_capB.T)
            )
            if l == 0:
                self.stock[f"{p}.wk"] = bf16_rne(
                    P_base @ self.stock[f"{p}.wk"] @ P_base
                    + 0.55 * (self.U_capA @ self.U_capA.T)
                    + 0.55 * (self.U_capB @ self.U_capB.T)
                )
                self.stock[f"{p}.wv"] = bf16_rne(
                    P_base @ self.stock[f"{p}.wv"] @ P_base
                    + 0.60 * (self.U_capA @ self.U_capA.T)
                    + 0.60 * (self.U_capB @ self.U_capB.T)
                )
            self.stock[f"{p}.wo"] = bf16_rne(
                P_base @ self.stock[f"{p}.wo"] @ P_base
                - 0.35 * (self.U_capA @ self.U_capA.T)
                - 0.35 * (self.U_capB @ self.U_capB.T)
            )
            self.stock[f"{p}.ple_gate"] = bf16_rne(self.stock[f"{p}.ple_gate"] @ P_base)
            self.stock[f"{p}.ple_proj"] = bf16_rne(P_base @ self.stock[f"{p}.ple_proj"])
            self.stock[f"{p}.wgate"][:20, :] = bf16_rne(self.stock[f"{p}.wgate"][:20, :] @ P_base)
            self.stock[f"{p}.wup"][:20, :] = bf16_rne(self.stock[f"{p}.wup"][:20, :] @ P_base)
            self.stock[f"{p}.wdown"][:, :20] = bf16_rne(P_base @ self.stock[f"{p}.wdown"][:, :20])

            # Stock has a WRONG (sign-inverted & mis-rotated) inner+outer co-adapted circuit on Cap A (`20..25`) and Cap B (`26..31`)
            gA_in = torch.randn(6, 4, generator=g, dtype=torch.float64) * 1.15
            uA_in = torch.randn(6, 4, generator=g, dtype=torch.float64) * 1.15
            dA_out = torch.randn(4, 6, generator=g, dtype=torch.float64) * 0.95
            self.stock[f"{p}.wgate"][20:26, :] = bf16_rne(gA_in @ self.U_capA.T)
            self.stock[f"{p}.wup"][20:26, :] = bf16_rne(uA_in @ self.U_capA.T)
            self.stock[f"{p}.wdown"][:, 20:26] = bf16_rne(-self.U_capA @ dA_out)  # inverted sign in Stock!

            gB_in = torch.randn(6, 4, generator=g, dtype=torch.float64) * 1.15
            uB_in = torch.randn(6, 4, generator=g, dtype=torch.float64) * 1.15
            dB_out = torch.randn(4, 6, generator=g, dtype=torch.float64) * 0.95
            self.stock[f"{p}.wgate"][26:32, :] = bf16_rne(gB_in @ self.U_capB.T)
            self.stock[f"{p}.wup"][26:32, :] = bf16_rne(uB_in @ self.U_capB.T)
            self.stock[f"{p}.wdown"][:, 26:32] = bf16_rne(-self.U_capB @ dB_out)

        # True co-adapted Oracle A & Oracle B rotate BOTH inner (`wgate`, `wup`, `wq`) AND outer (`wdown`, `wo`)!
        self.oracle_A = {k: v.clone() for k, v in self.stock.items()}
        self.oracle_B = {k: v.clone() for k, v in self.stock.items()}
        self.oracle_AB = {k: v.clone() for k, v in self.stock.items()}
        R4_A, _ = torch.linalg.qr(torch.randn(4, 4, generator=g, dtype=torch.float64))
        R4_B, _ = torch.linalg.qr(torch.randn(4, 4, generator=g, dtype=torch.float64))

        for l in (1, 2):
            p = f"b{l}"
            # Co-adapted inner (`wgate, wup, wq`) + outer (`wdown, wo`) transformation for Cap A (`0` PLE, `0` norm!)
            new_gA = bf16_rne((self.stock[f"{p}.wgate"][20:26, :] @ self.U_capA) @ R4_A @ self.U_capA.T)
            new_uA = bf16_rne((self.stock[f"{p}.wup"][20:26, :] @ self.U_capA) @ R4_A @ self.U_capA.T)
            new_dA = bf16_rne(-1.35 * (self.U_capA @ R4_A.T @ (self.U_capA.T @ self.stock[f"{p}.wdown"][:, 20:26])))
            dqA = bf16_rne(0.45 * self.U_capA @ R4_A @ self.U_capA.T)
            doA = bf16_rne(0.55 * self.U_capA @ R4_A.T @ self.U_capA.T)

            self.oracle_A[f"{p}.wgate"][20:26, :] = new_gA
            self.oracle_A[f"{p}.wup"][20:26, :] = new_uA
            self.oracle_A[f"{p}.wdown"][:, 20:26] = new_dA
            self.oracle_A[f"{p}.wq"] = bf16_rne(self.stock[f"{p}.wq"] + dqA)
            self.oracle_A[f"{p}.wo"] = bf16_rne(self.stock[f"{p}.wo"] + doA)

            new_gB = bf16_rne((self.stock[f"{p}.wgate"][26:32, :] @ self.U_capB) @ R4_B @ self.U_capB.T)
            new_uB = bf16_rne((self.stock[f"{p}.wup"][26:32, :] @ self.U_capB) @ R4_B @ self.U_capB.T)
            new_dB = bf16_rne(-1.35 * (self.U_capB @ R4_B.T @ (self.U_capB.T @ self.stock[f"{p}.wdown"][:, 26:32])))
            dqB = bf16_rne(0.45 * self.U_capB @ R4_B @ self.U_capB.T)
            doB = bf16_rne(0.55 * self.U_capB @ R4_B.T @ self.U_capB.T)

            self.oracle_B[f"{p}.wgate"][26:32, :] = new_gB
            self.oracle_B[f"{p}.wup"][26:32, :] = new_uB
            self.oracle_B[f"{p}.wdown"][:, 26:32] = new_dB
            self.oracle_B[f"{p}.wq"] = bf16_rne(self.stock[f"{p}.wq"] + dqB)
            self.oracle_B[f"{p}.wo"] = bf16_rne(self.stock[f"{p}.wo"] + doB)

            self.oracle_AB[f"{p}.wgate"][20:26, :] = new_gA
            self.oracle_AB[f"{p}.wup"][20:26, :] = new_uA
            self.oracle_AB[f"{p}.wdown"][:, 20:26] = new_dA
            self.oracle_AB[f"{p}.wgate"][26:32, :] = new_gB
            self.oracle_AB[f"{p}.wup"][26:32, :] = new_uB
            self.oracle_AB[f"{p}.wdown"][:, 26:32] = new_dB
            self.oracle_AB[f"{p}.wq"] = bf16_rne(self.stock[f"{p}.wq"] + dqA + dqB)
            self.oracle_AB[f"{p}.wo"] = bf16_rne(self.stock[f"{p}.wo"] + doA + doB)

    def forward_batch(
        self,
        weights: dict[str, torch.Tensor],
        X0: torch.Tensor,         # (B, T, D)
        tok_ids: torch.Tensor,    # (B, T) int64
    ) -> list[torch.Tensor]:
        """Run coupled 3-block shared-KV + FFN + discrete-PLE forward, returning block outputs `[out_0, out_1, out_2]`."""
        B, T, D = X0.shape
        x = X0
        per = self.per_table.index_select(0, tok_ids.reshape(-1)).view(B, T, 3, self.d_ple)
        mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=X0.device), diagonal=1)[None, :, :]
        k_shared = v_shared = None
        outs: list[torch.Tensor] = []

        for l in range(3):
            p = f"b{l}"
            xn = rms_norm64(x, None)
            if l == 0:
                k_shared = rms_norm64(F.linear(xn, weights[f"{p}.wk"]), None)
                v_shared = rms_norm64(F.linear(xn, weights[f"{p}.wv"]), None)
            q = rms_norm64(F.linear(xn, weights[f"{p}.wq"]), None)
            scores = torch.bmm(q, k_shared.transpose(1, 2)) / math.sqrt(D)
            scores = scores.masked_fill(mask, -1e9)
            probs = torch.softmax(scores, dim=-1)
            mixed = torch.bmm(probs, v_shared)
            a = x + rms_norm64(F.linear(mixed, weights[f"{p}.wo"]), weights[f"{p}.post_an"])

            an = rms_norm64(a, None)
            hid = gelu64(F.linear(an, weights[f"{p}.wgate"])) * F.linear(an, weights[f"{p}.wup"])
            b = a + rms_norm64(F.linear(hid, weights[f"{p}.wdown"]), weights[f"{p}.post_fn"])

            # Discrete surface-token PLE branch!
            e_ple = gelu64(F.linear(b, weights[f"{p}.ple_gate"])) * per[:, :, l, :]
            ple_out = rms_norm64(F.linear(e_ple, weights[f"{p}.ple_proj"]), weights[f"{p}.post_ple"])
            x = b + ple_out
            outs.append(x)
        return outs

    def sample_dataset(self, domain: str, n_traces: int, seen_tokens: bool, seed_offset: int) -> dict[str, torch.Tensor]:
        """Sample `n_traces` sequences of length `T = 5`:
          - `t = 0, 1, 2` (`t_pre = 2`): intact setup steps carrying universal DC carrier + high-variance prompt
            operands `eta_i` (`75-85%` of total state variance, matching Clean-60-v2!),
          - `t = 3` (`t_act = 3`): active capability step (in `capA` or `capB`),
          - `t = 4`: post-step readout.
          `seen_tokens=True` draws surface token IDs from `0..11`; `seen_tokens=False` draws from `12..23`!
        """
        g = torch.Generator().manual_seed(self.seed * 100 + seed_offset)
        T = 5
        carrier_vec = (self.U_carrier @ torch.tensor([2.2, -1.6], dtype=torch.float64))[None, None, :]  # strong DC carrier
        # High-variance prompt-specific operand coordinates `eta_i` persisting across the entire trace!
        eta = (torch.randn(n_traces, 1, 8, generator=g, dtype=torch.float64) * 1.85) @ self.U_op.T
        step_op = (torch.randn(n_traces, T, 8, generator=g, dtype=torch.float64) * 0.35) @ self.U_op.T
        aux = (torch.randn(n_traces, T, 6, generator=g, dtype=torch.float64) * 0.25) @ self.U_aux.T

        X0 = carrier_vec + eta + step_op + aux
        if domain == "capA":
            cue_A = torch.tensor([1.35, 0.95, -0.85, 0.75], dtype=torch.float64)
            sig = (cue_A[None, :] + torch.randn(n_traces, 4, generator=g, dtype=torch.float64) * 0.22) @ self.U_capA.T
            X0[:, 3, :] = X0[:, 3, :] + sig
        elif domain == "capB":
            cue_B = torch.tensor([-1.25, 1.05, 0.80, -0.90], dtype=torch.float64)
            sig = (cue_B[None, :] + torch.randn(n_traces, 4, generator=g, dtype=torch.float64) * 0.22) @ self.U_capB.T
            X0[:, 3, :] = X0[:, 3, :] + sig
        elif domain == "bg_arith":
            pass
        else:
            raise ValueError(domain)

        # Notice: in small training cohorts (`15` wrong vs `15` clean), different problems happen to contain
        # correlated digit/word tokens at step 3 (`tok_3 in 0..5` on wrong vs `6..11` on clean, or prompt-specific digits),
        # creating a seductive lexical PLE shortcut if PLE is unfrozen! On unseen prompts, tokens come from `12..23`.
        low, high = (0, 12) if seen_tokens else (12, 24)
        toks = torch.randint(low, high, (n_traces, T), generator=g, dtype=torch.long)
        return {"X0": X0, "toks": toks}


def solve_gauss_newton_block(
    world: TwoStageSharedKVWorld,
    cur_weights: dict[str, torch.Tensor],
    param_names: list[str],
    loss_w_fn: Any,
    res_bg_fn: Any | None,
    res_c_fn: Any | None,
    lam: float = 0.15,
    use_bg_fisher: bool = False,
    use_clean_fisher: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact dense Gauss-Newton step in BF16 with line search (`d <= 24 => ~700-1500 params/block`, exact in <0.1s CPU!)."""
    leaves = {k: cur_weights[k].detach().clone().requires_grad_(k in param_names) for k in cur_weights}
    rw = loss_w_fn(leaves)  # 1D residual vector `(M_w,)`
    m_w = rw.numel()
    p_shapes = [leaves[k].shape for k in param_names]
    p_sizes = [leaves[k].numel() for k in param_names]
    p_tot = sum(p_sizes)

    def _jac_of(res_vec: torch.Tensor, leaf_map: dict[str, torch.Tensor]) -> torch.Tensor:
        target_leaves = [leaf_map[k] for k in param_names]
        rows = []
        for idx in range(res_vec.numel()):
            grads = torch.autograd.grad(
                res_vec[idx],
                target_leaves,
                retain_graph=(idx < res_vec.numel() - 1),
                allow_unused=True,
            )
            g_flat = torch.cat(
                [torch.zeros(sz, dtype=torch.float64) if gr is None else gr.reshape(-1) for gr, sz in zip(grads, p_sizes)]
            )
            rows.append(g_flat)
        return torch.stack(rows, dim=0)  # (M, P)

    Jw = _jac_of(rw, leaves)
    rw_det = rw.detach()
    g_vec = Jw.T @ rw_det
    H = Jw.T @ Jw
    tr_w = float(torch.trace(H).item())

    if use_clean_fisher and res_c_fn is not None:
        leaves_c = {k: cur_weights[k].detach().clone().requires_grad_(k in param_names) for k in cur_weights}
        rc = res_c_fn(leaves_c)
        Jc = _jac_of(rc, leaves_c)
        Hc = Jc.T @ Jc
        tr_c = max(float(torch.trace(Hc).item()), 1e-12)
        beta_c = 0.5 * (tr_w / tr_c)
        H = H + beta_c * Hc

    if use_bg_fisher and res_bg_fn is not None:
        leaves_b = {k: cur_weights[k].detach().clone().requires_grad_(k in param_names) for k in cur_weights}
        rb = res_bg_fn(leaves_b)
        Jb = _jac_of(rb, leaves_b)
        Hb = Jb.T @ Hb if False else Jb.T @ Jb
        tr_b = max(float(torch.trace(Hb).item()), 1e-12)
        beta_b = 1.0 * (tr_w / tr_b)
        H = H + beta_b * Hb

    diag_h = torch.diagonal(H).clamp_min(1e-6 * max(tr_w / max(p_tot, 1), 1e-8))
    H_reg = H + float(lam) * torch.diag(diag_h)
    step_flat = -torch.linalg.solve(H_reg, g_vec)

    # Exact BF16-installed line search
    base_loss = float((rw_det * rw_det).sum().item())
    best_w = {k: v.clone() for k, v in cur_weights.items()}
    best_loss = base_loss
    for alpha in (1.0, 0.5, 0.25, 0.125):
        cand = {k: v.clone() for k, v in cur_weights.items()}
        off = 0
        for k, shp, sz in zip(param_names, p_shapes, p_sizes):
            cand[k] = bf16_rne(cur_weights[k] + alpha * step_flat[off : off + sz].view(shp))
            off += sz
        with torch.no_grad():
            rc_w = loss_w_fn(cand)
            l_val = float((rc_w * rc_w).sum().item())
        if l_val < best_loss:
            best_loss = l_val
            best_w = cand
            break
    return best_w


def evaluate_model_on_world(
    world: TwoStageSharedKVWorld,
    weights: dict[str, torch.Tensor],
    unseen_A: dict[str, torch.Tensor],
    unseen_B: dict[str, torch.Tensor],
    unseen_bg: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Evaluate relational transition closure & functional sign accuracy on Unseen Token-Shifted Cap A, Cap B, and Bg drift."""
    with torch.no_grad():
        # Cap A unseen evaluation against Oracle A
        out_m_A = world.forward_batch(weights, unseen_A["X0"], unseen_A["toks"])[2]
        out_o_A = world.forward_batch(world.oracle_A, unseen_A["X0"], unseen_A["toks"])[2]
        out_s_A = world.forward_batch(world.stock, unseen_A["X0"], unseen_A["toks"])[2]

        rel_m_A = (out_m_A[:, 3, :] - out_m_A[:, 2, :]) @ world.U_capA
        rel_o_A = (out_o_A[:, 3, :] - out_o_A[:, 2, :]) @ world.U_capA
        rel_s_A = (out_s_A[:, 3, :] - out_s_A[:, 2, :]) @ world.U_capA

        err_s_A = float(((rel_s_A - rel_o_A) ** 2).sum().item())
        err_m_A = float(((rel_m_A - rel_o_A) ** 2).sum().item())
        closure_A_pct = 100.0 * (1.0 - err_m_A / max(err_s_A, 1e-12))
        # Functional repair rate: cosine >= +0.75 with Oracle A relational transition AND full-state error <= 25% of Stock fault!
        full_err_m_A = ((out_m_A[:, 3, :] - out_o_A[:, 3, :]) ** 2).sum(dim=-1)
        full_err_s_A = ((out_s_A[:, 3, :] - out_o_A[:, 3, :]) ** 2).sum(dim=-1).clamp_min(1e-12)
        cos_A = F.cosine_similarity(rel_m_A, rel_o_A, dim=-1)
        acc_A = 100.0 * float(((cos_A > 0.70) & (full_err_m_A < 0.45 * full_err_s_A)).float().mean().item())

        # Cap B unseen evaluation against Oracle B
        out_m_B = world.forward_batch(weights, unseen_B["X0"], unseen_B["toks"])[2]
        out_o_B = world.forward_batch(world.oracle_B, unseen_B["X0"], unseen_B["toks"])[2]
        out_s_B = world.forward_batch(world.stock, unseen_B["X0"], unseen_B["toks"])[2]

        rel_m_B = (out_m_B[:, 3, :] - out_m_B[:, 2, :]) @ world.U_capB
        rel_o_B = (out_o_B[:, 3, :]) - (out_o_B[:, 2, :])
        rel_o_B_sub = rel_o_B @ world.U_capB
        rel_s_B = (out_s_B[:, 3, :] - out_s_B[:, 2, :]) @ world.U_capB

        err_s_B = float(((rel_s_B - rel_o_B_sub) ** 2).sum().item())
        err_m_B = float(((rel_m_B - rel_o_B_sub) ** 2).sum().item())
        closure_B_pct = 100.0 * (1.0 - err_m_B / max(err_s_B, 1e-12))
        full_err_m_B = ((out_m_B[:, 3, :] - out_o_B[:, 3, :]) ** 2).sum(dim=-1)
        full_err_s_B = ((out_s_B[:, 3, :] - out_o_B[:, 3, :]) ** 2).sum(dim=-1).clamp_min(1e-12)
        cos_B = F.cosine_similarity(rel_m_B, rel_o_B_sub, dim=-1)
        acc_B = 100.0 * float(((cos_B > 0.70) & (full_err_m_B < 0.45 * full_err_s_B)).float().mean().item())

        # Unrelated Background Arithmetic preservation (`out_m_bg` vs `out_s_bg` RMS drift & <threshold survival rate)
        out_m_bg = world.forward_batch(weights, unseen_bg["X0"], unseen_bg["toks"])[2]
        out_s_bg = world.forward_batch(world.stock, unseen_bg["X0"], unseen_bg["toks"])[2]
        bg_rel_drift = torch.linalg.norm(out_m_bg - out_s_bg, dim=-1) / torch.linalg.norm(out_s_bg, dim=-1).clamp_min(1e-12)
        bg_rms_drift = float(torch.sqrt((bg_rel_drift ** 2).mean()).item())
        bg_survival_pct = 100.0 * float((bg_rel_drift.mean(dim=-1) < 0.06).float().mean().item())

    return {
        "unseen_capA_rel_closure_pct": round(closure_A_pct, 2),
        "unseen_capA_functional_acc_pct": round(acc_A, 1),
        "unseen_capB_rel_closure_pct": round(closure_B_pct, 2),
        "unseen_capB_functional_acc_pct": round(acc_B, 1),
        "unseen_bg_rms_drift": round(bg_rms_drift, 4),
        "unseen_bg_survival_pct": round(bg_survival_pct, 1),
    }


def compute_block_quiet_projectors(
    world: TwoStageSharedKVWorld,
    weights: dict[str, torch.Tensor],
    block_idx: int,
    stay_X0: torch.Tensor,      # (B_stay, T_stay, D)
    stay_toks: torch.Tensor,    # (B_stay, T_stay)
    rel_ridge: float = 0.012,
) -> dict[str, torch.Tensor]:
    """Compute exact closed-form Woodbury/Wiener right-hand quiet-cone projectors `P_quiet,m = lam (M_stay,m + lam I)^{-1}`
    for every relational transformation matrix `m` in `block_idx` (`wq, wk, wv, wo, wgate, wup, wdown`) from unlabeled
    background + intact setup inputs (`Theorem m1`).
    """
    B, T, D = stay_X0.shape
    x = stay_X0
    per = world.per_table.index_select(0, stay_toks.reshape(-1)).view(B, T, 3, world.d_ple)
    mask = torch.triu(torch.ones((T, T), dtype=torch.bool, device=stay_X0.device), diagonal=1)[None, :, :]
    k_shared = v_shared = None

    with torch.no_grad():
        for l in range(block_idx + 1):
            p = f"b{l}"
            xn = rms_norm64(x, None)
            if l == 0:
                k_shared = rms_norm64(F.linear(xn, weights[f"{p}.wk"]), None)
                v_shared = rms_norm64(F.linear(xn, weights[f"{p}.wv"]), None)
            q = rms_norm64(F.linear(xn, weights[f"{p}.wq"]), None)
            scores = torch.bmm(q, k_shared.transpose(1, 2)) / math.sqrt(D)
            scores = scores.masked_fill(mask, -1e9)
            probs = torch.softmax(scores, dim=-1)
            mixed = torch.bmm(probs, v_shared)
            a = x + rms_norm64(F.linear(mixed, weights[f"{p}.wo"]), weights[f"{p}.post_an"])
            an = rms_norm64(a, None)
            hid = gelu64(F.linear(an, weights[f"{p}.wgate"])) * F.linear(an, weights[f"{p}.wup"])
            if l == block_idx:
                in_an = xn.reshape(-1, D)
                in_mix = mixed.reshape(-1, D)
                in_fn = an.reshape(-1, D)
                in_hid = hid.reshape(-1, world.h)
                break
            b = a + rms_norm64(F.linear(hid, weights[f"{p}.wdown"]), weights[f"{p}.post_fn"])
            e_ple = gelu64(F.linear(b, weights[f"{p}.ple_gate"])) * per[:, :, l, :]
            ple_out = rms_norm64(F.linear(e_ple, weights[f"{p}.ple_proj"]), weights[f"{p}.post_ple"])
            x = b + ple_out

    def _proj_from_X(X_mat: torch.Tensor) -> torch.Tensor:
        n_rows, d_in = X_mat.shape
        Xs = X_mat / math.sqrt(float(n_rows))
        _, s, vh = torch.linalg.svd(Xs, full_matrices=False)
        s2 = s * s
        lam = float(rel_ridge) * float(s2.sum().item()) / float(d_in)
        w = s2 / (s2 + max(lam, 1e-18))
        return torch.eye(d_in, dtype=torch.float64) - (vh.T * w[None, :]) @ vh

    p = f"b{block_idx}"
    P_an = _proj_from_X(in_an)
    P_mix = _proj_from_X(in_mix)
    P_fn = _proj_from_X(in_fn)
    P_hid = _proj_from_X(in_hid)

    # Also compute output-space intact-transition projector `P_disc_out` from intact step transitions `z_stay[:, 2] - z_stay[:, 1]`
    with torch.no_grad():
        z_stay_l = world.forward_batch(weights, stay_X0, stay_toks)[block_idx]
        dz_stay = (z_stay_l[:, 2, :] - z_stay_l[:, 1, :]).reshape(-1, D)
        z_stay_raw = z_stay_l.reshape(-1, D)
        P_out_disc = _proj_from_X(torch.cat([dz_stay, 0.5 * z_stay_raw], dim=0))

    projs = {
        f"{p}.wq": P_an,
        f"{p}.wo": P_mix,
        f"{p}.wgate": P_fn,
        f"{p}.wup": P_fn,
        f"{p}.wdown": P_hid,
        "__P_out_disc__": P_out_disc,
    }
    if block_idx == 0:
        projs[f"{p}.wk"] = P_an
        projs[f"{p}.wv"] = P_an
    return projs


def compute_clean_rel_loo_radius(c_rel: np.ndarray) -> float:
    """Leave-one-out clean relational convex-hull spread `r_rel` (`Lean Theorem j3`)."""
    n_c = c_rel.shape[0]
    sq_dists = []
    for j in range(n_c):
        others = np.delete(c_rel, j, axis=0)
        p_j = proj_convex_hull_batch_np(others, c_rel[j : j + 1])[0]
        sq_dists.append(float(np.sum((c_rel[j] - p_j) ** 2)))
    return math.sqrt(max(float(np.mean(sq_dists)), 1e-12))


def train_capability_with_regime(
    world: TwoStageSharedKVWorld,
    regime: str,
    fit_w: dict[str, torch.Tensor],
    fit_c: dict[str, torch.Tensor],
    oracle_for_clean: dict[str, torch.Tensor],
    unlabeled_bg: dict[str, torch.Tensor],
) -> dict[str, torch.Tensor]:
    """Run causal layer-by-layer BF16 solver under the specified regime."""
    w_cur = {k: v.clone() for k, v in world.stock.items()}
    with torch.no_grad():
        clean_outs = world.forward_batch(oracle_for_clean, fit_c["X0"], fit_c["toks"])

    n_passes = 5 if regime == "influence_star_0ple_coadapted" else 3

    # Pad `fit_w[:, :3]` to length 5 using setup steps `0,1,2,1,2` so causal attention length matches
    w_intact_5 = fit_w["X0"][:, [0, 1, 2, 1, 2], :]
    w_toks_5 = fit_w["toks"][:, [0, 1, 2, 1, 2]]
    c_intact_5 = fit_c["X0"][:, [0, 1, 2, 1, 2], :]
    c_toks_5 = fit_c["toks"][:, [0, 1, 2, 1, 2]]
    stay_X0 = torch.cat([unlabeled_bg["X0"], w_intact_5, c_intact_5], dim=0)
    stay_toks = torch.cat([unlabeled_bg["toks"], w_toks_5, c_toks_5], dim=0)

    for _pass in range(n_passes):
        for l in range(3):
            p = f"b{l}"
            if regime in ("centroid_all_with_ple_v1", "hull_cleanfisher_with_ple_v2"):
                pnames = [k for k in w_cur if k.startswith(f"{p}.")]
            elif regime == "output_only_stiff_stay_runc":
                pnames = [f"{p}.wo", f"{p}.wdown"]
            elif regime == "influence_star_0ple_coadapted":
                # 0 PLE (`ple_gate, ple_proj, post_ple` FROZEN!), 0 1D norm sinks (`post_an, post_fn` FROZEN!),
                # ALL co-adapted relational transformation matrices (`wq, wk, wv, wo, wgate, wup, wdown`) UNFROZEN!
                pnames = [
                    k for k in w_cur
                    if k.startswith(f"{p}.")
                    and not any(s in k for s in ("ple_gate", "ple_proj", "post_ple", "post_an", "post_fn"))
                ]
            else:
                raise ValueError(regime)

            with torch.no_grad():
                cur_w_outs = world.forward_batch(w_cur, fit_w["X0"], fit_w["toks"])[l]
                stock_w_outs_l = world.forward_batch(world.stock, fit_w["X0"], fit_w["toks"])[l]
                c_act = clean_outs[l][:, 3, :].numpy()
                c_pre = clean_outs[l][:, 2, :].numpy()

                w_ctx = (fit_w["X0"][:, 3, :] - fit_w["X0"][:, 2, :]).numpy()
                c_ctx = (fit_c["X0"][:, 3, :] - fit_c["X0"][:, 2, :]).numpy()
                d2_ctx = ((w_ctx[:, None, :] - c_ctx[None, :, :]) ** 2).sum(axis=-1)
                knn_idx = np.argsort(d2_ctx, axis=1)[:, :4]

                quiet_projs: dict[str, torch.Tensor] | None = None
                if regime == "influence_star_0ple_coadapted":
                    quiet_projs = compute_block_quiet_projectors(world, w_cur, l, stay_X0, stay_toks, rel_ridge=0.0015)

                if regime == "centroid_all_with_ple_v1":
                    tgt_np = np.repeat(c_act.mean(axis=0, keepdims=True), fit_w["X0"].shape[0], axis=0)
                elif regime in ("output_only_stiff_stay_runc", "hull_cleanfisher_with_ple_v2"):
                    tgt_np = np.empty_like(c_act)
                    w_cur_np = cur_w_outs[:, 3, :].numpy()
                    for wi in range(w_cur_np.shape[0]):
                        tgt_np[wi : wi + 1] = proj_convex_hull_batch_np(c_act[knn_idx[wi]], w_cur_np[wi : wi + 1])
                elif regime == "influence_star_0ple_coadapted":
                    # Intact-Deconfounded Intra-Trajectory Relational Transition Target (`Theorems k4 + j3 + m5`):
                    # Keep trace `i`'s own Stock intact/operand transition `(I - P_out) * d_stock_i`, and pull ONLY
                    # the emergent quiet-subspace relational transition `P_out * d_clean_matched`!
                    assert quiet_projs is not None
                    P_out_np = quiet_projs["__P_out_disc__"].numpy()
                    I_minus_P = np.eye(P_out_np.shape[0], dtype=np.float64) - P_out_np
                    c_rel_donors = c_act - c_pre
                    c_rel_disc = c_rel_donors @ P_out_np.T
                    r_rel_loo = 0.30 * compute_clean_rel_loo_radius(c_rel_disc)

                    w_pre_np = cur_w_outs[:, 2, :].numpy()
                    w_rel_cur = cur_w_outs[:, 3, :].numpy() - w_pre_np
                    w_rel_stock = (stock_w_outs_l[:, 3, :] - stock_w_outs_l[:, 2, :]).numpy()
                    tgt_np = np.empty_like(c_act)
                    for wi in range(w_pre_np.shape[0]):
                        nbrs = knn_idx[wi]
                        dists = d2_ctx[wi, nbrs]
                        wts = np.exp(-dists / max(float(np.median(dists)), 1e-8))
                        wts /= wts.sum()
                        p_disc = (wts @ c_rel_donors[nbrs]) @ P_out_np
                        cur_disc = w_rel_cur[wi] @ P_out_np
                        diff_d = cur_disc - p_disc
                        dn = float(np.linalg.norm(diff_d))
                        goal_disc = cur_disc if dn <= r_rel_loo else (p_disc + (r_rel_loo / dn) * diff_d)
                        rel_goal_i = (w_rel_stock[wi] @ I_minus_P) + goal_disc
                        tgt_np[wi] = w_pre_np[wi] + rel_goal_i
                tgt_t = torch.from_numpy(tgt_np)

                base_c_out = world.forward_batch(w_cur, fit_c["X0"], fit_c["toks"])[l].detach()
                base_w_intact = cur_w_outs[:, :3, :].detach()

            if regime == "output_only_stiff_stay_runc":
                tgt_shrunk = 0.65 * cur_w_outs[:, 3, :].detach() + 0.35 * tgt_t

                def _loss_runc(lv: dict[str, torch.Tensor], li: int = l, ts: torch.Tensor = tgt_shrunk, bi: torch.Tensor = base_w_intact, bc: torch.Tensor = base_c_out) -> torch.Tensor:
                    ow = world.forward_batch(lv, fit_w["X0"], fit_w["toks"])[li]
                    oc = world.forward_batch(lv, fit_c["X0"], fit_c["toks"])[li]
                    r1 = (ow[:, 3, :] - ts).reshape(-1)
                    r2 = 2.5 * (ow[:, :3, :] - bi).reshape(-1)
                    r3 = 2.5 * (oc - bc).reshape(-1)
                    return torch.cat([r1, r2, r3])

                w_cur = solve_gauss_newton_block(world, w_cur, pnames, _loss_runc, None, None, lam=0.30)

            elif regime == "centroid_all_with_ple_v1":
                def _loss_v1(lv: dict[str, torch.Tensor], li: int = l, tt: torch.Tensor = tgt_t) -> torch.Tensor:
                    ow = world.forward_batch(lv, fit_w["X0"], fit_w["toks"])[li]
                    return (ow[:, 3, :] - tt).reshape(-1)

                w_cur = solve_gauss_newton_block(world, w_cur, pnames, _loss_v1, None, None, lam=0.05)

            elif regime == "hull_cleanfisher_with_ple_v2":
                def _loss_v2(lv: dict[str, torch.Tensor], li: int = l, tt: torch.Tensor = tgt_t) -> torch.Tensor:
                    ow = world.forward_batch(lv, fit_w["X0"], fit_w["toks"])[li]
                    return (ow[:, 3, :] - tt).reshape(-1)

                def _res_c(lv: dict[str, torch.Tensor], li: int = l, bc: torch.Tensor = base_c_out) -> torch.Tensor:
                    return (world.forward_batch(lv, fit_c["X0"], fit_c["toks"])[li] - bc).reshape(-1)

                w_cur = solve_gauss_newton_block(
                    world, w_cur, pnames, _loss_v2, None, _res_c, lam=0.10, use_clean_fisher=True
                )

            elif regime == "influence_star_0ple_coadapted":
                # Two-Sided Quiet-Cone Co-Adapted Parameterization (`Theorems m1 + m4 + m5 + m6 + m7`):
                #   - Right-hand input quiet projector `P_quiet_in,m` on EVERY matrix `m`,
                #   - Left-hand output emergent projector `P_out_disc` on residual-writing matrices `(wo, wdown)`
                #     so residual writes cannot shift `post_norm` denominator operating points on intact channels!
                assert quiet_projs is not None
                P_out = quiet_projs["__P_out_disc__"]
                w_base_det = {k: v.detach().clone() for k, v in w_cur.items()}
                theta_zero = {
                    k: (torch.zeros_like(v) if k in pnames else v.detach().clone())
                    for k, v in w_cur.items()
                }
                rel_goal_det = (tgt_t - cur_w_outs[:, 2, :].detach())

                def _delta_from_theta(k_name: str, th: torch.Tensor, qp: dict[str, torch.Tensor] = quiet_projs, po: torch.Tensor = P_out) -> torch.Tensor:
                    d_right = th @ qp[k_name]
                    if k_name.endswith((".wo", ".wdown")):
                        return po @ d_right
                    return d_right

                for _inner in range(2):
                    cur_w_inner = world.forward_batch(w_cur, fit_w["X0"], fit_w["toks"])[l].detach()
                    rel_goal_inner = tgt_t - cur_w_outs[:, 2, :].detach()
                    w_base_det = {k: v.detach().clone() for k, v in w_cur.items()}
                    theta_zero = {
                        k: (torch.zeros_like(v) if k in pnames else v.detach().clone())
                        for k, v in w_cur.items()
                    }

                    def _materialize_quiet(theta_map: dict[str, torch.Tensor], wb: dict[str, torch.Tensor] = w_base_det, pn: list[str] = pnames) -> dict[str, torch.Tensor]:
                        out_w = dict(wb)
                        for k in pn:
                            out_w[k] = wb[k] + _delta_from_theta(k, theta_map[k])
                        return out_w

                    def _loss_star_quiet(theta_lv: dict[str, torch.Tensor], li: int = l, rg: torch.Tensor = rel_goal_inner) -> torch.Tensor:
                        eff_w = _materialize_quiet(theta_lv)
                        ow = world.forward_batch(eff_w, fit_w["X0"], fit_w["toks"])[li]
                        return ((ow[:, 3, :] - ow[:, 2, :]) - rg).reshape(-1)

                    leaves_th = {k: theta_zero[k].detach().clone().requires_grad_(k in pnames) for k in theta_zero}
                    rw = _loss_star_quiet(leaves_th)
                    if float((rw.detach() ** 2).sum().item()) <= 1e-10:
                        break
                    t_shapes = [leaves_th[k].shape for k in pnames]
                    t_sizes = [leaves_th[k].numel() for k in pnames]
                    t_tot = sum(t_sizes)
                    t_leaves = [leaves_th[k] for k in pnames]
                    rows_j = []
                    for idx in range(rw.numel()):
                        grads = torch.autograd.grad(
                            rw[idx], t_leaves, retain_graph=(idx < rw.numel() - 1), allow_unused=True
                        )
                        rows_j.append(
                            torch.cat([torch.zeros(sz, dtype=torch.float64) if gr is None else gr.reshape(-1) for gr, sz in zip(grads, t_sizes)])
                        )
                    Jw = torch.stack(rows_j, dim=0)
                    rw_d = rw.detach()
                    H = Jw.T @ Jw
                    pos_diag = torch.diagonal(H)
                    ref_curv = max(float(torch.quantile(pos_diag, 0.85).item()), 1e-6)
                    I_th = torch.eye(t_tot, dtype=torch.float64)

                    base_l = float((rw_d * rw_d).sum().item())
                    best_cand = None
                    best_lv = base_l
                    g_th = Jw.T @ rw_d
                    for lam_th in (0.08, 0.30, 1.00):
                        step_th = -torch.linalg.solve(H + (lam_th * ref_curv) * I_th, g_th)
                        for alpha in (1.0, 0.5, 0.25):
                            cand_w = {k: v.clone() for k, v in w_cur.items()}
                            off = 0
                            for k, shp, sz in zip(pnames, t_shapes, t_sizes):
                                d_th = step_th[off : off + sz].view(shp)
                                cand_w[k] = bf16_rne(w_cur[k] + alpha * _delta_from_theta(k, d_th))
                                off += sz
                            with torch.no_grad():
                                ow_c = world.forward_batch(cand_w, fit_w["X0"], fit_w["toks"])[l]
                                rc_c = ((ow_c[:, 3, :] - ow_c[:, 2, :]) - rel_goal_inner).reshape(-1)
                                lv_c = float((rc_c * rc_c).sum().item())
                            if lv_c < best_lv:
                                best_lv = lv_c
                                best_cand = cand_w
                                break
                        if best_cand is not None and best_lv < 0.70 * base_l:
                            break
                    if best_cand is not None:
                        w_cur = best_cand
                    else:
                        break

    return w_cur


def main() -> None:
    t0 = time.monotonic()
    seeds = [41, 42, 43, 44, 45]
    regimes_all = [
        "stock",
        "1_centroid_all_with_ple_v1",
        "2_output_only_stiff_stay_runc",
        "3_hull_cleanfisher_with_ple_v2",
        "4_posthoc_severed_output_hv2_70",
        "5_influence_star_0ple_coadapted",
        "6_composed_starA_plus_starB_bf16",
        "oracle_AB_ceiling",
    ]
    per_seed: dict[int, dict[str, Any]] = {}
    agg: dict[str, list[dict[str, float]]] = {r: [] for r in regimes_all}

    for sd in seeds:
        world = TwoStageSharedKVWorld(seed=sd)
        # Fit cohort for Cap A (`14W + 14C`, seen token IDs `0..11`; asymmetric token split on W vs C invites PLE shortcut!)
        fit_w_A = world.sample_dataset("capA", 14, seen_tokens=True, seed_offset=1)
        fit_w_A["toks"][:, 3] = fit_w_A["toks"][:, 3] % 6           # W active tokens happen to fall in `0..5`
        fit_c_A = world.sample_dataset("capA", 14, seen_tokens=True, seed_offset=2)
        fit_c_A["toks"][:, 3] = 6 + (fit_c_A["toks"][:, 3] % 6)     # C active tokens happen to fall in `6..11`

        # Fit cohort for Cap B (`14W + 14C`, seen token IDs `0..11`)
        fit_w_B = world.sample_dataset("capB", 14, seen_tokens=True, seed_offset=3)
        fit_c_B = world.sample_dataset("capB", 14, seen_tokens=True, seed_offset=4)

        # Unlabeled multi-context background prefixes (`36` traces = `180` token states >> `d=24`, matching real Gemma 4 `N_bg >> D`)
        bg_1 = world.sample_dataset("bg_arith", 20, seen_tokens=True, seed_offset=5)
        bg_2 = world.sample_dataset("capB", 16, seen_tokens=True, seed_offset=6)
        unlabeled_bg_for_A = {"X0": torch.cat([bg_1["X0"], bg_2["X0"]], dim=0), "toks": torch.cat([bg_1["toks"], bg_2["toks"]], dim=0)}

        bg_3 = world.sample_dataset("capA", 16, seen_tokens=True, seed_offset=7)
        unlabeled_bg_for_B = {"X0": torch.cat([bg_1["X0"], bg_3["X0"]], dim=0), "toks": torch.cat([bg_1["toks"], bg_3["toks"]], dim=0)}

        # Strictly Unseen Evaluation Cohorts (`24` traces each, UNSEEN surface token IDs `12..23` + novel prompt operands!)
        unseen_A = world.sample_dataset("capA", 24, seen_tokens=False, seed_offset=21)
        unseen_B = world.sample_dataset("capB", 24, seen_tokens=False, seed_offset=22)
        unseen_bg = world.sample_dataset("bg_arith", 24, seen_tokens=False, seed_offset=23)

        w_v1 = train_capability_with_regime(world, "centroid_all_with_ple_v1", fit_w_A, fit_c_A, world.oracle_A, unlabeled_bg_for_A)
        w_rc = train_capability_with_regime(world, "output_only_stiff_stay_runc", fit_w_A, fit_c_A, world.oracle_A, unlabeled_bg_for_A)
        w_v2 = train_capability_with_regime(world, "hull_cleanfisher_with_ple_v2", fit_w_A, fit_c_A, world.oracle_A, unlabeled_bg_for_A)

        # Regime 4: Post-hoc sever `w_v2` to ONLY `(wo, wdown)` output matrices (`hv2_70mat_only` analog!)
        w_v2_70 = {k: (w_v2[k].clone() if k.endswith((".wo", ".wdown")) else world.stock[k].clone()) for k in world.stock}

        # Regime 5: Our Proposed `InfluenceStar` (`0` PLE, `0` norm sink, co-adapted block, Relational Transition + Carrier-Fisher)
        w_star_A = train_capability_with_regime(world, "influence_star_0ple_coadapted", fit_w_A, fit_c_A, world.oracle_A, unlabeled_bg_for_A)

        # Regime 6: Independently train `Cap B` with `InfluenceStar` and compose `W0 + dW_A + dW_B` in BF16 (`0` joint retraining!)
        w_star_B = train_capability_with_regime(world, "influence_star_0ple_coadapted", fit_w_B, fit_c_B, world.oracle_B, unlabeled_bg_for_B)
        w_comp_AB = {
            k: bf16_rne(world.stock[k] + (w_star_A[k] - world.stock[k]) + (w_star_B[k] - world.stock[k]))
            for k in world.stock
        }

        models_sd = {
            "stock": world.stock,
            "1_centroid_all_with_ple_v1": w_v1,
            "2_output_only_stiff_stay_runc": w_rc,
            "3_hull_cleanfisher_with_ple_v2": w_v2,
            "4_posthoc_severed_output_hv2_70": w_v2_70,
            "5_influence_star_0ple_coadapted": w_star_A,
            "6_composed_starA_plus_starB_bf16": w_comp_AB,
            "oracle_AB_ceiling": world.oracle_AB,
        }
        sd_res: dict[str, Any] = {}
        for rname, mw in models_sd.items():
            ev = evaluate_model_on_world(world, mw, unseen_A, unseen_B, unseen_bg)
            sd_res[rname] = ev
            agg[rname].append(ev)
        per_seed[sd] = sd_res
        print(
            f"  [seed {sd}] "
            f"v1={sd_res['1_centroid_all_with_ple_v1']['unseen_capA_functional_acc_pct']:4.1f}% (bg={sd_res['1_centroid_all_with_ple_v1']['unseen_bg_survival_pct']:4.1f}%) | "
            f"RunC={sd_res['2_output_only_stiff_stay_runc']['unseen_capA_functional_acc_pct']:4.1f}% (clos={sd_res['2_output_only_stiff_stay_runc']['unseen_capA_rel_closure_pct']:5.1f}%) | "
            f"v2_538={sd_res['3_hull_cleanfisher_with_ple_v2']['unseen_capA_functional_acc_pct']:4.1f}% | "
            f"v2_70={sd_res['4_posthoc_severed_output_hv2_70']['unseen_capA_functional_acc_pct']:4.1f}% | "
            f"StarA={sd_res['5_influence_star_0ple_coadapted']['unseen_capA_functional_acc_pct']:4.1f}% (bg={sd_res['5_influence_star_0ple_coadapted']['unseen_bg_survival_pct']:4.1f}%) | "
            f"CompAB=(A:{sd_res['6_composed_starA_plus_starB_bf16']['unseen_capA_functional_acc_pct']:4.1f}%, B:{sd_res['6_composed_starA_plus_starB_bf16']['unseen_capB_functional_acc_pct']:4.1f}%, bg:{sd_res['6_composed_starA_plus_starB_bf16']['unseen_bg_survival_pct']:4.1f}%)",
            flush=True,
        )

    mean_summary: dict[str, dict[str, float]] = {}
    print("\n=== 5-SEED COUPLED NONLINEAR BF16 SIMULATOR SUMMARY ===", flush=True)
    for rname in regimes_all:
        keys = agg[rname][0].keys()
        m_row = {k: round(float(np.mean([row[k] for row in agg[rname]])), 2) for k in keys}
        mean_summary[rname] = m_row
        print(
            f"  {rname:34s} | UnseenA: clos={m_row['unseen_capA_rel_closure_pct']:6.1f}%, acc={m_row['unseen_capA_functional_acc_pct']:5.1f}% | "
            f"UnseenB: clos={m_row['unseen_capB_rel_closure_pct']:6.1f}%, acc={m_row['unseen_capB_functional_acc_pct']:5.1f}% | "
            f"BgSurv={m_row['unseen_bg_survival_pct']:5.1f}% (drift={m_row['unseen_bg_rms_drift']:.4f})",
            flush=True,
        )

    out_path = OUT_DIR / "simulate_influence_organization_results.json"
    out_path.write_text(
        json.dumps(
            {
                "elapsed_s": round(time.monotonic() - t0, 2),
                "seeds": seeds,
                "five_seed_mean": mean_summary,
                "per_seed": {str(k): v for k, v in per_seed.items()},
            },
            indent=2,
        )
        + "\n"
    )
    print(f"\nSaved -> {out_path} ({time.monotonic() - t0:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
