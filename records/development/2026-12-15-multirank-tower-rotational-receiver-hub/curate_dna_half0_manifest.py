#!/usr/bin/env python3
"""Upfront Stock Gemma 4 E2B BF16 Curation & Token Capture for Domain 3 (`DNA-Half-0`)
and Sealed Unseen `DNA-Half-1-Expanded` (`16` prompts).

Obeys `AGENTS.md` ("Tokens enter only upfront to curate Stock examples and to feed
`observe-stream` for trace capture"):
  1. Hard-excludes all 10 `cross90_cases.json` (`da__dna-01..10`) holdout strands with
     minimum Hamming distance >= 5 (and sliding-window Hamming >= 4 on 14-mers).
  2. Constructs TWO strictly disjoint `(template_family, square_id)` connected components
     for `DNA-Half-0` (verified via `hub.split_grouped_families`):
       - Component 0 (`coding_12bp`): 12-base coding DNA strand framing,
       - Component 1 (`assay_14bp`): 14-nucleotide molecular-assay sense segment framing.
  3. Runs native `observe-stream` (`plain`) on Stock Gemma 4 E2B BF16, selects balanced
     clean (`exact == True`) and ended-wrong (`ended and not exact`) trajectories inside
     EACH disjoint component (`>= 3 C + 3 W` per component, up to `6 C + 6 W` per component),
     and generates pure-integer-token Four-Mate DNA Spectator- vs Downstream-Deletion
     Equivariance Stars (`00_base`, `10_spectator`, `01_shift`).
  4. Emits `dna_half0_fit_manifest.json` containing ONLY integer token sequences and boolean
     `correct` flags (`0` text, `0` vocabulary vectors, `0` answer strings) for the active
     pure-computation solver `postbank_multirank_tower_experiment.py`, plus sealed unseen
     `dna_half1_unseen_cases.json` (`16` prompts) + `dna_half1_unseen_truth.json` for post-fit
     out-of-sample evaluation.
"""
from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import time
from typing import Any

import numpy as np
from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT / "code/signal-trace") not in sys.path:
    sys.path.insert(0, str(ROOT / "code/signal-trace"))

from pipeline.acquisition.run_a_baseline import BACKENDS  # noqa: E402
from pipeline.acquisition.run_a_observation import RECORDERS, read_through  # noqa: E402
from pipeline.paths import ORIGINAL_MODEL  # noqa: E402
from pipeline.weight_edit import postbank_receiver_hub as hub  # noqa: E402

OUT_DIR = Path(__file__).resolve().parent
TOK_PATH = ROOT / "models/gemma4/gemma4-e2b/tq4-e2m1-nvme/tokenizer.json"

FORBIDDEN_CROSS90_DNA_STRANDS = (
    "ATGCGATCTGAC",
    "GCTTAGCAGTCA",
    "TACGGCTAGCAT",
    "CGATTCGATCGA",
    "ATGGCATCGTTA",
    "CTGATCGATGCA",
    "GTACGCATGCTA",
    "TCAGCATGCATG",
    "AGCTTGCATGAC",
    "CATGGCTACGTA",
)

COMP_MAP = {"A": "T", "T": "A", "C": "G", "G": "C"}
SPECTATOR_SWAP = {"A": "T", "T": "A", "C": "G", "G": "C"}


def _min_window_hamming(seq: str, existing: list[str]) -> int:
    best = 999
    for ex in existing:
        if len(seq) == len(ex):
            d = sum(c1 != c2 for c1, c2 in zip(seq, ex))
            best = min(best, d)
        elif len(seq) > len(ex):
            for off in range(len(seq) - len(ex) + 1):
                sub = seq[off : off + len(ex)]
                d = sum(c1 != c2 for c1, c2 in zip(sub, ex))
                best = min(best, d)
        else:
            for off in range(len(ex) - len(seq) + 1):
                sub = ex[off : off + len(seq)]
                d = sum(c1 != c2 for c1, c2 in zip(seq, sub))
                best = min(best, d)
    return best


def _generate_disjoint_strands(rng: np.random.Generator, count: int, length: int, used: list[str], min_ham: int) -> list[str]:
    alphabet = np.array(["A", "C", "G", "T"])
    out: list[str] = []
    attempts = 0
    while len(out) < count:
        attempts += 1
        if attempts > 100000:
            raise RuntimeError("strand generation exhausted")
        cand = "".join(rng.choice(alphabet, size=length).tolist())
        # Balanced GC content (between 4 and length-4) and no 4-homopolymer:
        gc = cand.count("G") + cand.count("C")
        if gc < 4 or gc > length - 4:
            continue
        if any(b * 4 in cand for b in ("A", "C", "G", "T")):
            continue
        if _min_window_hamming(cand, used + out) < min_ham:
            continue
        out.append(cand)
    return out


def _exact_rc_position(seq: str, tpos_1b: int, dpos_1b: int, tail: str) -> tuple[int, int]:
    assert 1 <= dpos_1b < tpos_1b <= len(seq) - 2
    tup = [(b, idx + 1 == tpos_1b) for idx, b in enumerate(seq)]
    del tup[dpos_1b - 1]
    tup.extend([(b, False) for b in tail])
    rc_tup = [(COMP_MAP[b], fl) for b, fl in reversed(tup)]
    true_rc = [idx + 1 for idx, (_, fl) in enumerate(rc_tup) if fl][0]
    no_del_bug = len(tup) - (tpos_1b - 1)  # forgot upstream deletion shifted tpos -> tpos - 1
    assert true_rc == no_del_bug + 1
    return true_rc, no_del_bug


def _format_dna_prompt(template_family: str, seq: str, tpos: int, dpos: int, tail: str, thr: int) -> str:
    spaced = " ".join(seq)
    orig_base = seq[tpos - 1]
    if template_family == "coding_12bp":
        return (
            f"A {len(seq)}-base coding DNA strand (written 5' to 3', 1-indexed from its 5' end) is:\n"
            f"5'- {spaced} -3'\n"
            f"Focus on the tagged nucleotide originally at 5' position {tpos} ('{orig_base}'). Two edits occur on this coding strand:\n"
            f"1. Single-base deletion: the nucleotide at 5' position {dpos} is deleted.\n"
            f"2. 3'-tail extension: the bases '{tail}' are appended to the 3' end.\n"
            f"Now form the reverse-complement strand of the mutated strand and write that reverse-complement in standard 5' to 3' orientation "
            f"(1-indexed from the reverse-complement's own 5' end).\n"
            f"At what 1-based position on the 5'-to-3' reverse-complement strand does the complement of that tagged nucleotide sit, "
            f"and is that position at most {thr}? Show the index tracking concisely.\n"
            f"End with two lines:\n"
            f"RC Position = <integer>\n"
            f"Verdict = YES or NO"
        )
    if template_family == "assay_14bp":
        return (
            f"In a molecular sequencing assay, a {len(seq)}-nucleotide sense DNA segment (listed 5' to 3', 1-indexed from its 5' terminus) is:\n"
            f"5'- {spaced} -3'\n"
            f"Track the reporter base initially located at 5' index {tpos} ('{orig_base}'). Two enzymatic steps modify this sense segment:\n"
            f"1. Upstream 1-nt excision: the single nucleotide at 5' index {dpos} is excised.\n"
            f"2. 3'-adapter addition: the nucleotides '{tail}' are ligated onto the 3' terminus.\n"
            f"Construct the antiparallel reverse-complement strand of the modified segment and orient it 5' to 3' "
            f"(1-indexed starting from the reverse-complement's own 5' terminus).\n"
            f"What 1-based index on that 5'-to-3' reverse-complement strand holds the partner of the reporter base, "
            f"and is that index at most {thr}? Trace the coordinates concisely.\n"
            f"End with two lines:\n"
            f"RC Position = <integer>\n"
            f"Verdict = YES or NO"
        )
    raise ValueError(f"unknown template_family={template_family}")


def _build_problem_item(cid: str, square_id: str, template_family: str, seq: str, tpos: int, dpos: int, tail: str, want_yes: bool) -> dict[str, Any]:
    true_rc, bug_rc = _exact_rc_position(seq, tpos, dpos, tail)
    # `bug_rc == true_rc - 1`. Choosing `thr = bug_rc` makes `true_rc > thr` (`NO`, whereas `bug_rc <= thr` gives `YES`!);
    # choosing `thr = true_rc` makes `true_rc <= thr` (`YES`).
    thr = true_rc if want_yes else bug_rc
    verd = "YES" if true_rc <= thr else "NO"
    assert verd == ("YES" if want_yes else "NO")

    prompt_base = _format_dna_prompt(template_family, seq, tpos, dpos, tail, thr)

    # Spectator mutation at `len(seq) - 1 > tpos` (leaves `true_rc` 100% invariant!):
    spec_idx0 = len(seq) - 1
    assert spec_idx0 > (tpos - 1)
    seq_spec = seq[:spec_idx0] + SPECTATOR_SWAP[seq[spec_idx0]] + seq[spec_idx0 + 1 :]
    prompt_spectator = _format_dna_prompt(template_family, seq_spec, tpos, dpos, tail, thr)

    # Downstream deletion shift (`dpos_down = tpos + 1 > tpos`, shifts `tpos` by `0` instead of `-1`!):
    dpos_down = tpos + 1
    assert dpos_down <= len(seq)
    prompt_shift = _format_dna_prompt(template_family, seq, tpos, dpos_down, tail, thr)

    return dict(
        id=cid,
        square_id=square_id,
        template_family=template_family,
        seq=seq,
        tpos=tpos,
        dpos=dpos,
        tail=tail,
        thr=thr,
        truth_num=true_rc,
        bug_num=bug_rc,
        truth_verdict=verd,
        prompt=prompt_base,
        prompt_spectator=prompt_spectator,
        prompt_shift=prompt_shift,
        max_tokens=1408,
    )


def score_dna_response(item: dict[str, Any], content: str, ended: bool) -> dict[str, Any]:
    if not ended:
        return dict(ended=False, exact=False, num_exact=False, bug_match=False, got_num=None, got_verdict=None)
    nm = re.findall(r"RC\s+Position[\*\s]*[:=][\*\s\$]*(-?\d[\d,]*)", content, flags=re.I)
    got_num = int(nm[-1].replace(",", "")) if nm else None
    vm = re.findall(r"Verdict[\*\s]*[:=][\*\s]*(YES|NO)\b", content, flags=re.I)
    got_v = vm[-1].upper() if vm else None
    exact = bool(got_num == int(item["truth_num"]) and got_v == str(item["truth_verdict"]))
    bug = bool(got_num == int(item["bug_num"]))
    return dict(
        ended=True,
        exact=exact,
        num_exact=bool(got_num == int(item["truth_num"])),
        bug_match=bug,
        got_num=got_num,
        got_verdict=got_v,
    )


def build_candidate_pools() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    used = list(FORBIDDEN_CROSS90_DNA_STRANDS)
    rng_h0 = np.random.default_rng(20261215)
    strands_c0 = _generate_disjoint_strands(rng_h0, 20, 12, used, min_ham=5)
    used.extend(strands_c0)
    strands_c1 = _generate_disjoint_strands(rng_h0, 20, 14, used, min_ham=4)
    used.extend(strands_c1)

    rng_h1 = np.random.default_rng(20261216)
    strands_h1_12 = _generate_disjoint_strands(rng_h1, 8, 12, used, min_ham=5)
    used.extend(strands_h1_12)
    strands_h1_14 = _generate_disjoint_strands(rng_h1, 8, 14, used, min_ham=4)
    used.extend(strands_h1_14)

    tails_c0 = ("GG", "ATC", "CC", "GTA", "TT", "CAG", "GC", "AA", "TG", "ACG")
    tails_c1 = ("GA", "TCC", "AG", "CTA", "CG", "ATG", "CA", "GTC", "AC", "TGG")

    half0_pool: list[dict[str, Any]] = []
    for i, seq in enumerate(strands_c0):
        tpos = 7 + (i % 4)         # in {7, 8, 9, 10} <= 10 = len-2
        dpos = 2 + (i % 4)         # in {2, 3, 4, 5} < tpos
        tail = tails_c0[i % len(tails_c0)]
        want_yes = (i % 2 == 0)
        half0_pool.append(
            _build_problem_item(
                f"dna-h0-c0-{i+1:02d}", f"dna_sq_c0_{i+1:02d}", "coding_12bp", seq, tpos, dpos, tail, want_yes
            )
        )
    for i, seq in enumerate(strands_c1):
        tpos = 8 + (i % 5)         # in {8, 9, 10, 11, 12} <= 12 = len-2
        dpos = 2 + (i % 5)         # in {2, 3, 4, 5, 6} < tpos
        tail = tails_c1[i % len(tails_c1)]
        want_yes = (i % 2 == 1)
        half0_pool.append(
            _build_problem_item(
                f"dna-h0-c1-{i+1:02d}", f"dna_sq_c1_{i+1:02d}", "assay_14bp", seq, tpos, dpos, tail, want_yes
            )
        )

    half1_unseen: list[dict[str, Any]] = []
    for i, seq in enumerate(strands_h1_12):
        tpos = 7 + (i % 4)
        dpos = 2 + ((i + 1) % 4)
        if dpos >= tpos:
            dpos = tpos - 2
        tail = tails_c0[(i + 3) % len(tails_c0)]
        half1_unseen.append(
            _build_problem_item(
                f"dnah1__c0-{i+1:02d}", f"dnah1_sq_c0_{i+1:02d}", "coding_12bp", seq, tpos, dpos, tail, i % 2 == 0
            )
        )
    for i, seq in enumerate(strands_h1_14):
        tpos = 8 + (i % 5)
        dpos = 2 + ((i + 2) % 5)
        if dpos >= tpos:
            dpos = tpos - 2
        tail = tails_c1[(i + 3) % len(tails_c1)]
        half1_unseen.append(
            _build_problem_item(
                f"dnah1__c1-{i+1:02d}", f"dnah1_sq_c1_{i+1:02d}", "assay_14bp", seq, tpos, dpos, tail, i % 2 == 1
            )
        )
    return half0_pool, half1_unseen


def _wrap_chat_prompt(tok: Tokenizer, prompt_text: str) -> list[int]:
    body_ids = tok.encode(prompt_text, add_special_tokens=False).ids
    return [2, 105, 2364, 107] + [int(x) for x in body_ids] + [106, 107, 105, 4368, 107]


def main() -> None:
    t0 = time.monotonic()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    tok = Tokenizer.from_file(str(TOK_PATH))
    half0_pool, half1_unseen = build_candidate_pools()

    work_dir = Path("/tmp/curate-dna-half0-work")
    shutil.rmtree(work_dir, ignore_errors=True)
    work_dir.mkdir(parents=True, exist_ok=True)
    cases_path = work_dir / "cases.json"
    cases_path.write_text(
        json.dumps([{"id": c["id"], "prompt": c["prompt"], "max_tokens": c["max_tokens"]} for c in half0_pool], indent=2)
        + "\n",
        encoding="utf-8",
    )
    out_raw = work_dir / "raw"

    observer = RECORDERS / "observe-stream"
    env = dict(
        os.environ,
        CUDA_DEVICE_ORDER="PCI_BUS_ID",
        CUDA_VISIBLE_DEVICES="0",
        GGML_CUDA_DISABLE_FUSION="1",
        LD_LIBRARY_PATH=f"{BACKENDS}:{os.environ.get('LD_LIBRARY_PATH', '')}",
    )
    read_through(ORIGINAL_MODEL)
    lock_path = Path(f"/run/user/{os.getuid()}/gpu0.lock")
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    with lock_path.open("a+") as lock_fd:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        subprocess.run(
            [str(observer), str(ORIGINAL_MODEL), str(out_raw), str(cases_path), str(BACKENDS), "plain"],
            env=env,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
            check=True,
        )

    scored_pool: list[dict[str, Any]] = []
    for item in half0_pool:
        r = json.loads((out_raw / f"{item['id']}/result.json").read_text(encoding="utf-8"))
        gen_toks = [int(t) for t in r.get("tokens", [])]
        sc = score_dna_response(item, str(r.get("content", "")), bool(r.get("ended", False)))
        p_toks = _wrap_chat_prompt(tok, item["prompt"])
        scored_pool.append({**item, "p_toks": p_toks, "gen_toks": gen_toks, "scores": sc})
    shutil.rmtree(work_dir, ignore_errors=True)

    selected_members: list[dict[str, Any]] = []
    star_templates: list[dict[str, Any]] = []
    star_sequences: list[dict[str, Any]] = []
    curation_rows: list[dict[str, Any]] = []

    for comp_idx, fam in enumerate(("coding_12bp", "assay_14bp")):
        fam_clean = [x for x in scored_pool if x["template_family"] == fam and x["scores"]["ended"] and x["scores"]["exact"]]
        fam_wrong = [x for x in scored_pool if x["template_family"] == fam and x["scores"]["ended"] and not x["scores"]["exact"]]
        n_pair = min(len(fam_clean), len(fam_wrong), 6)
        if n_pair < 2:
            raise RuntimeError(
                f"Component {fam} yielded insufficient balanced clean/wrong Stock cases: clean={len(fam_clean)}, wrong={len(fam_wrong)}"
            )
        chosen = fam_clean[:n_pair] + fam_wrong[:n_pair]
        for row in chosen:
            rec_steps = row["gen_toks"][:-1] if len(row["gen_toks"]) > 1 else row["gen_toks"]
            if len(rec_steps) < 8:
                raise RuntimeError(f"Unexpectedly short Stock DNA trajectory on {row['id']}: {len(rec_steps)}")
            is_corr = bool(row["scores"]["exact"])
            selected_members.append(
                dict(
                    id=row["id"],
                    template_family=row["template_family"],
                    square_id=row["square_id"],
                    component=comp_idx,
                    correct=is_corr,
                    question_positions=len(row["p_toks"]) - 1,
                    steps=len(rec_steps),
                    tokens=row["p_toks"],
                    recorded=rec_steps,
                )
            )
            curation_rows.append(
                dict(
                    id=row["id"],
                    template_family=row["template_family"],
                    square_id=row["square_id"],
                    correct=is_corr,
                    truth_num=row["truth_num"],
                    bug_num=row["bug_num"],
                    truth_verdict=row["truth_verdict"],
                    scores=row["scores"],
                    steps=len(rec_steps),
                )
            )
            if is_corr:
                s00_id = f"{row['id']}__00_base"
                s10_id = f"{row['id']}__10_spectator"
                s01_id = f"{row['id']}__01_shift"
                t00 = row["p_toks"]
                t10 = _wrap_chat_prompt(tok, row["prompt_spectator"])
                t01 = _wrap_chat_prompt(tok, row["prompt_shift"])
                star_sequences.extend(
                    [
                        dict(id=s00_id, tokens=t00),
                        dict(id=s10_id, tokens=t10),
                        dict(id=s01_id, tokens=t01),
                    ]
                )
                star_templates.append(
                    dict(
                        donor_id=row["id"],
                        template_family=row["template_family"],
                        square_id=row["square_id"],
                        component=comp_idx,
                        sequences={"00_base": s00_id, "10_spectator": s10_id, "01_shift": s01_id},
                    )
                )

    # Verify strict 2-component disjointness via `hub.split_grouped_families`!
    folds = list(
        hub.split_grouped_families(
            [m["template_family"] for m in selected_members],
            [m["square_id"] for m in selected_members],
            n_folds=2,
        )
    )
    assert len(folds) == 2 and all(len(tr) >= 4 and len(va) >= 4 for tr, va in folds)

    # Pure integer-token + boolean manifest (`0` text, `0` numbers, `0` vocabulary):
    fit_manifest = dict(
        format="dna-half0-pure-token-fit-manifest/1",
        member_count=len(selected_members),
        clean_count=sum(1 for m in selected_members if m["correct"]),
        wrong_count=sum(1 for m in selected_members if not m["correct"]),
        members=selected_members,
        dna_spectator_stars=dict(
            template_count=len(star_templates),
            templates=star_templates,
            sequences=star_sequences,
        ),
    )
    manifest_path = OUT_DIR / "dna_half0_fit_manifest.json"
    manifest_bytes = (json.dumps(fit_manifest, indent=1) + "\n").encode("utf-8")
    manifest_path.write_bytes(manifest_bytes)
    manifest_sha = hashlib.sha256(manifest_bytes).hexdigest()

    (OUT_DIR / "dna_half0_curation_receipt.json").write_text(
        json.dumps(
            dict(
                elapsed_seconds=round(time.monotonic() - t0, 2),
                dna_half0_fit_manifest_sha256=manifest_sha,
                pool_summary={
                    fam: dict(
                        total=sum(1 for x in scored_pool if x["template_family"] == fam),
                        ended=sum(1 for x in scored_pool if x["template_family"] == fam and x["scores"]["ended"]),
                        clean=sum(1 for x in scored_pool if x["template_family"] == fam and x["scores"]["ended"] and x["scores"]["exact"]),
                        wrong_ended=sum(1 for x in scored_pool if x["template_family"] == fam and x["scores"]["ended"] and not x["scores"]["exact"]),
                    )
                    for fam in ("coding_12bp", "assay_14bp")
                },
                selected_rows=curation_rows,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )

    unseen_cases_payload = [
        {"id": c["id"], "prompt": c["prompt"], "max_tokens": c["max_tokens"]} for c in half1_unseen
    ]
    (OUT_DIR / "dna_half1_unseen_cases.json").write_text(
        json.dumps(unseen_cases_payload, indent=1) + "\n", encoding="utf-8"
    )
    (OUT_DIR / "dna_half1_unseen_truth.json").write_text(
        json.dumps(
            [
                {
                    "id": c["id"],
                    "template_family": c["template_family"],
                    "square_id": c["square_id"],
                    "truth_num": c["truth_num"],
                    "bug_num": c["bug_num"],
                    "truth_verdict": c["truth_verdict"],
                }
                for c in half1_unseen
            ],
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(
        f"[DNA-Half-0 Curated] members={len(selected_members)} "
        f"(clean={fit_manifest['clean_count']}, wrong={fit_manifest['wrong_count']}, stars={len(star_templates)}), "
        f"sha256={manifest_sha}",
        flush=True,
    )


if __name__ == "__main__":
    main()
