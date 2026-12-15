#!/usr/bin/env python3
"""Stage 1A Probe 6 (Fixed Layout):
1. Inspect `subspace-trace-stock-stage-a-v2/final-checkpoint` (`state.json` + `native.bin`) and `cont2`:
   Did single-prompt 538-tensor training modify `token_embd['▁block']` / `per_layer_token_embd['▁block']`
   while leaving `'▁cart'` and `'▁sled'` untouched, and where did its layer weight energy land?
2. Inspect `E -> T` (`families.json` `per_matrix`) layer-by-layer weight energy across all 35 blocks
   for both `attn_output` and `ffn_down` repairs!
3. Project Stock's L4 quadratic neurons, D1's write/read vectors, and `harmony_v2`'s `L31/L32` `inp_gate`/`proj`
   deltas onto clean English/math/physics role tokens (filtering out rare multilingual tokens).
"""
from __future__ import annotations

import json
from pathlib import Path
import re
import gguf
import numpy as np
import torch
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[4]
STOCK_PATH = ROOT / "models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf"
D1_PATH = Path("/tmp/r2-d1/gguf-bf16-physics-background-edit-2026-11-07/attention-output-16.gguf")
HV2_PATH = ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v2/working/best.gguf"
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"


def load_tensor(tmap: dict[str, gguf.ReaderTensor], name: str) -> np.ndarray:
    t = tmap[name]
    arr = t.data
    if t.tensor_type == gguf.GGMLQuantizationType.F32:
        return np.array(arr, dtype=np.float32, copy=True)
    elif t.tensor_type == gguf.GGMLQuantizationType.BF16:
        u16 = arr.view(np.uint16)
        return torch.from_numpy(np.array(u16, copy=True)).view(torch.bfloat16).float().numpy()
    raise ValueError(t.tensor_type)


def main() -> None:
    tok = Tokenizer.from_file(str(TOK_PATH))
    r_stk = gguf.GGUFReader(str(STOCK_PATH), "r")
    t_stk = {t.name: t for t in r_stk.tensors}

    # ==================== 1. SUBSPACE_V2 & CONT2 538-TENSOR CHECKPOINT WEIGHT AUDIT ====================
    print("=== 1. SUBSPACE_V2 (`Step 11`) & PRECHOICE (`cont2 Step 57`) WEIGHT-DELTA ANATOMY ===")
    for tag, cdir in [
        ("subspace_v2_step11", ROOT / "studies/04-round-2-overlap/runs/subspace-trace-stock-stage-a-v2/final-checkpoint"),
        ("prechoice_cont2_step57", ROOT / "studies/04-round-2-overlap/runs/prechoice-trace-stock-stage-a-cont2/final-checkpoint"),
    ]:
        st = json.loads((cdir / "state.json").read_text())
        inv_by_name = {e["name"]: e for e in st["inventory"]}
        bin_path = cdir / "native.bin"
        raw_bytes = np.memmap(bin_path, dtype=np.uint8, mode="r")

        changed_by_fam: dict[str, list[tuple[float, str, int]]] = {}
        emb_changes = []
        block_tid = tok.encode(" block", add_special_tokens=False).ids[0]
        cart_tid = tok.encode(" cart", add_special_tokens=False).ids[0]
        sled_tid = tok.encode(" sled", add_special_tokens=False).ids[0]

        for lay in st["layout"]:
            name = lay["name"]
            spec = inv_by_name[name]
            off = int(lay["offset_bytes"])
            nbytes = int(lay["bytes"])
            chunk = raw_bytes[off : off + nbytes]

            if spec.get("sparse_rows"):
                rows = lay["remainder"]["rows"]
                width = int(spec["shape"][1])
                # Note: native.bin stores the FULL tensor bytes (805MB / 4.69GB!), only remainder is sparse rows!
                stk_u16 = t_stk[name].data.view(np.uint16).reshape(-1, width)
                new_u16 = np.frombuffer(chunk, dtype=np.uint16).reshape(-1, width)
                if name == "token_embd.weight":
                    print(f"  [{tag}] token ids in active rows? block({block_tid})={block_tid in rows}, cart({cart_tid})={cart_tid in rows}, sled({sled_tid})={sled_tid in rows}")
                for tid in rows:
                    if not np.array_equal(new_u16[tid], stk_u16[tid]):
                        vn = torch.from_numpy(new_u16[tid].copy()).view(torch.bfloat16).float().numpy()
                        vs = torch.from_numpy(stk_u16[tid].copy()).view(torch.bfloat16).float().numpy()
                        rel = float(np.linalg.norm(vn - vs) / max(float(np.linalg.norm(vs)), 1e-12))
                        emb_changes.append((rel, name, tid, tok.id_to_token(int(tid))))
            else:
                stk_t = t_stk[name]
                if spec["native_type"] == "bf16":
                    u16_new = np.frombuffer(chunk, dtype=np.uint16)
                    u16_stk = stk_t.data.view(np.uint16).reshape(-1)
                    if not np.array_equal(u16_new, u16_stk):
                        n_diff = int(np.sum(u16_new != u16_stk))
                        vn = torch.from_numpy(u16_new.copy()).view(torch.bfloat16).float().numpy()
                        vs = torch.from_numpy(u16_stk.copy()).view(torch.bfloat16).float().numpy()
                        rel = float(np.linalg.norm(vn - vs) / max(float(np.linalg.norm(vs)), 1e-12))
                    else:
                        n_diff, rel = 0, 0.0
                else:
                    f_new = np.frombuffer(chunk, dtype=np.float32)
                    f_stk = np.asarray(stk_t.data, dtype=np.float32).reshape(-1)
                    if not np.array_equal(f_new, f_stk):
                        n_diff = int(np.sum(f_new != f_stk))
                        rel = float(np.linalg.norm(f_new - f_stk) / max(float(np.linalg.norm(f_stk)), 1e-12))
                    else:
                        n_diff, rel = 0, 0.0
                fam = name.split(".")[2] if name.startswith("blk.") else name
                changed_by_fam.setdefault(fam, []).append((rel, name, n_diff))

        print(f"  [{tag}] Active-token embedding rows modified: {len(emb_changes)}")
        for rel, ename, tid, tstr in sorted(emb_changes, key=lambda x: -x[0])[:12]:
            print(f"    {ename:<28} tok={tid:<6} {repr(tstr):<16} dW/W={rel*100:.4f}%")
        # Also specifically print ' block' if in emb_changes!
        for rel, ename, tid, tstr in emb_changes:
            if tid == block_tid:
                print(f"    --> SPECIFICALLY ' block': {ename} dW/W={rel*100:.4f}%")
        for fk, flist in sorted(changed_by_fam.items()):
            nz = [x for x in flist if x[2] > 0]
            if nz:
                top1 = max(nz, key=lambda x: x[0])
                mean_r = np.mean([x[0] for x in flist])
                print(f"  Family {fk:<22}: {len(nz):2d}/{len(flist):2d} chg | vals={sum(x[2] for x in nz):7d} | mean_rel={mean_r*100:.4f}% | max={top1[1]} ({top1[0]*100:.4f}%)")

    # ==================== 2. E -> T (`families.json` `per_matrix`) DEPTH PROFILE ====================
    print("\n=== 2. DISJOINT E -> T (`continuation-4` -> `resume-174`) 70-MATRIX DEPTH PROFILE ===")
    fam_json = json.loads((ROOT / "records/development/2026-11-17-descent-sign-swap/families.json").read_text())
    pm = fam_json["per_matrix"]
    print("per_matrix keys:", list(pm[0].keys()) if isinstance(pm, list) else list(pm.keys())[:5])
    rows_pm = pm if isinstance(pm, list) else list(pm.values())
    key_name = "tensor" if "tensor" in rows_pm[0] else ("matrix" if "matrix" in rows_pm[0] else "name")
    attn_m = [x for x in rows_pm if "attn_output" in str(x.get(key_name, ""))]
    ffn_m = [x for x in rows_pm if "ffn_down" in str(x.get(key_name, ""))]
    tot_a = sum(float(x["squared_displacement"]) for x in attn_m)
    tot_f = sum(float(x["squared_displacement"]) for x in ffn_m)
    print("Top 8 Attn-Output matrices in (T - E) by squared displacement share:")
    for x in sorted(attn_m, key=lambda z: -float(z["squared_displacement"]))[:8]:
        sh = float(x["squared_displacement"]) / tot_a
        print(f"  {x[key_name]:<28} share={sh:6.2%} changed={x['changed_native_codes']:7d} sq_disp={x['squared_displacement']:.6e}")
    print("Top 8 FFN-Down matrices in (T - E) by squared displacement share:")
    for x in sorted(ffn_m, key=lambda z: -float(z["squared_displacement"]))[:8]:
        sh = float(x["squared_displacement"]) / tot_f
        print(f"  {x[key_name]:<28} share={sh:6.2%} changed={x['changed_native_codes']:7d} sq_disp={x['squared_displacement']:.6e}")

    # ==================== 3. CLEAN ASCII/PHYSICS VOCAB PROJECTION OF STOCK L4, D1, AND HARMONY_V2 PLE ====================
    print("\n=== 3. TASK/OPERATOR/ASCII PROJECTION OF WEIGHT CIRCUITS ===")
    emb_f32 = load_tensor(t_stk, "token_embd.weight")
    ascii_ids = []
    for tid in range(emb_f32.shape[0]):
        s = tok.id_to_token(tid)
        if s is None:
            continue
        clean = s.replace("▁", "")
        if 1 <= len(clean) <= 14 and re.fullmatch(r"[A-Za-z0-9+\-*/=<>^().]+", clean):
            ascii_ids.append(tid)
    ascii_ids_arr = np.array(ascii_ids, dtype=np.int32)
    emb_ascii = emb_f32[ascii_ids_arr]
    emb_ascii_norm = emb_ascii / np.maximum(np.linalg.norm(emb_ascii, axis=1, keepdims=True), 1e-8)

    def top_ascii(v: np.ndarray, k: int = 8) -> tuple[list[str], list[str]]:
        vn = v.astype(np.float32) / max(float(np.linalg.norm(v)), 1e-12)
        sc = emb_ascii_norm @ vn
        pi = np.argsort(sc)[-k:][::-1]
        ni = np.argsort(sc)[:k]
        return (
            [f"{repr(tok.id_to_token(int(ascii_ids_arr[i])))}({sc[i]:+.3f})" for i in pi],
            [f"{repr(tok.id_to_token(int(ascii_ids_arr[i])))}({sc[i]:+.3f})" for i in ni],
        )

    wg4 = load_tensor(t_stk, "blk.4.ffn_gate.weight")
    wu4 = load_tensor(t_stk, "blk.4.ffn_up.weight")
    wd4 = load_tensor(t_stk, "blk.4.ffn_down.weight")
    pfn4 = load_tensor(t_stk, "blk.4.post_ffw_norm.weight")
    c4 = np.sum(wg4 * wu4, axis=1) / np.maximum(np.linalg.norm(wg4, axis=1) * np.linalg.norm(wu4, axis=1), 1e-12)
    top_q_idx = int(np.argmax(c4))
    bot_q_idx = int(np.argmin(c4))
    print(f"Stock L4 #1 positive quadratic neuron j={top_q_idx} (cos={c4[top_q_idx]:+.4f}):")
    print("  gate read (+):", top_ascii(wg4[top_q_idx])[0])
    print("  down write(+):", top_ascii(wd4[:, top_q_idx] * pfn4)[0])
    print(f"Stock L4 #1 negative quadratic neuron j={bot_q_idx} (cos={c4[bot_q_idx]:+.4f}):")
    print("  gate read (+):", top_ascii(wg4[bot_q_idx])[0])
    print("  down write(+):", top_ascii(wd4[:, bot_q_idx] * pfn4)[0])

    # D1 ASCII projections!
    if D1_PATH.exists():
        r_d1 = gguf.GGUFReader(str(D1_PATH), "r")
        t_d1 = {t.name: t for t in r_d1.tensors}
        dW_d1 = load_tensor(t_d1, "blk.16.attn_output.weight") - load_tensor(t_stk, "blk.16.attn_output.weight")
        u_d1, _, vt_d1 = np.linalg.svd(dW_d1.astype(np.float64), full_matrices=False)
        u0_eff = u_d1[:, 0] * load_tensor(t_stk, "blk.16.post_attention_norm.weight")
        print("\nD1 `blk.16.attn_output` top-1 write vector u0_eff ASCII (+):", top_ascii(u0_eff)[0])
        print("D1 `blk.16.attn_output` top-1 write vector u0_eff ASCII (-):", top_ascii(u0_eff)[1])

    # Harmony_v2 L32 PLE hijack!
    r_hv2 = gguf.GGUFReader(str(HV2_PATH), "r")
    t_hv2 = {t.name: t for t in r_hv2.tensors}
    d_proj32 = load_tensor(t_hv2, "blk.32.proj.weight") - load_tensor(t_stk, "blk.32.proj.weight")
    pn32 = load_tensor(t_stk, "blk.32.post_norm.weight")
    u_p32, s_p32, vt_p32 = np.linalg.svd(d_proj32.astype(np.float64), full_matrices=False)
    print(f"\nHarmony_v2 `blk.32.proj` delta SVD top5={np.round(s_p32[:5], 4)} (rank-1 share={s_p32[0]**2/np.sum(s_p32**2):.1%}):")
    print("  Write dir u0 * post_norm32 ASCII (+):", top_ascii(u_p32[:, 0] * pn32)[0])
    print("  Write dir u0 * post_norm32 ASCII (-):", top_ascii(u_p32[:, 0] * pn32)[1])
    ple_all = t_stk["per_layer_token_embd.weight"].data.view(np.uint16).reshape(-1, 8960)
    ple_ascii_32 = torch.from_numpy(ple_all[ascii_ids_arr, 32*256:33*256].copy()).view(torch.bfloat16).float().numpy()
    ple_ascii_32_n = ple_ascii_32 / np.maximum(np.linalg.norm(ple_ascii_32, axis=1, keepdims=True), 1e-8)
    ple_sc = ple_ascii_32_n @ vt_p32[0].astype(np.float32)
    top_ple = np.argsort(np.abs(ple_sc))[-12:][::-1]
    print("  L32 PLE token embeddings read most strongly by Harmony_v2's `blk.32.proj` top singular vector:")
    print("   ", [f"{repr(tok.id_to_token(int(ascii_ids_arr[i])))}({ple_sc[i]:+.3f})" for i in top_ple])


if __name__ == "__main__":
    main()
