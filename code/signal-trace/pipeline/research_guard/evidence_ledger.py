"""Replay recorded decisions by shard and case. No decoding, fitting, code execution or network."""
import argparse
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
DEV = ROOT / "records/development"
OUT = ROOT / "records/retrospectives/2026-12-14-unified-paired-evidence-ledger"
INVENTORY = ROOT / "records/maintenance-runs/2026-12-14-checkpoint-artifact-inventory/inventory.json"
PACKETS = {
    "xray": ("13-capability-signal-blockage-xray", "xray"),
    "receiver": ("13-capability-signal-blockage-xray/part2_receiver_coupling", "xray"),
    "V": ("14-v-subspace-unblocking-and-coupling", "v_subspace"),
    "Q": ("14-postbank-q20to26-r-anchor", "postbank_q20to26"),
    "S": ("14-dual-four-mate-and-hub3", "dual_four_mate_and_hub3"),
    "C": ("14-compose-hub3-q23to25-and-v1b-retain", "compose_hub3_and_v1b_retain"),
    "B": ("14-second-domain-symbolic-postbank", "second_domain_symbolic_postbank"),
}


# Replay labels describe the evaluation, not a new intervention.
COMPARATORS = {
    "samecard_armV2_Q13to26_NoRAnchor": "V2",
    "samecard_armV1b_Retain": "V1b",
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def unique(items):
    result = {}
    for key, value in items:
        require(key not in result, f"duplicate: {key}")
        result[key] = value
    return result


def read(file):
    return json.loads(file.read_text(encoding="utf8"), object_pairs_hook=unique)


def digest(data):
    return hashlib.sha256(data).hexdigest()


def canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, indent=2) + "\n"


def indexed(rows, n):
    result = unique((r["id"], r) for r in rows)
    require(len(result) == n, f"expected {n} distinct cases, got {len(result)}")
    return result


def paired(stock, arm):
    require(stock.keys() == arm.keys(), "case set mismatch")
    kept, gained, lost = [], [], []
    for key in sorted(stock):
        if stock[key]:
            (kept if arm[key] else lost).append(key)
        elif arm[key]:
            gained.append(key)
    k, g, l = map(len, (kept, gained, lost))
    return dict(kept=kept, gained=gained, lost=lost, kgl=[k, g, l],
                stock=k+l, score=k+g, net=g-l, n=len(arm))


def pairs(tasks):
    groups = {k[:-1] for k in tasks}
    require(len(groups) == 12 and {g+s for g in groups for s in "yn"} == tasks.keys(),
            "incomplete Symbolic pairs")
    return {g: tasks[g+"y"] and tasks[g+"n"] for g in groups}


def endpoints(grade, universe):
    sym = indexed(grade["symbolic_unseen_half1"]["per_case_24"], 24)
    p2 = indexed(grade["physics_p2_1792"]["problems"], 16)
    da = indexed(grade["dna_and_arith"]["per_case"], 20)
    cond = indexed(grade["conditional_30"]["per_case_30"], 30)
    for prefix, rows in (("sym", sym), ("p2", p2), ("da", da), ("c30", cond)):
        require({prefix+"__"+key for key in rows} <= universe["cross90"], prefix+" ID mismatch")
    audit = grade["physics_p2_dollar_safe_audit"]
    rescue = audit["rescued_by_dollar_safe"]
    raw = {k: r["exact"] for k, r in p2.items()}
    require(len(rescue) == len(set(rescue)) and all(not raw[k] for k in rescue), "invalid rescue")
    adjusted = {k: passed or k in rescue for k, passed in raw.items()}
    require({k for k, v in adjusted.items() if v} == set(audit["kept_ids"] + audit["new_ids"])
            and sum(adjusted.values()) == audit["dollar_safe_exact_of_16"], "adjustment drift")
    metrics = dict(p2_raw=raw, p2=adjusted, tier_a={k:v for k,v in adjusted.items() if k.startswith("p2a-")},
                   symbolic={k:r["task_exact"] for k,r in sym.items()},
                   op={k:r["op_ok"] for k,r in sym.items()},
                   time={k:bool(r["time_live"]) for k,r in sym.items()},
                   conditional={k:r["full_exact"] for k,r in cond.items()})
    metrics["both_correct"] = pairs(metrics["symbolic"])
    for name, domain in (("dna", "antiparallel_dna_indel_frame"), ("arith", "nonframe_3digit_alternating_arith")):
        metrics[name] = {k:r["exact"] for k,r in da.items() if r["domain"] == domain}
        require(len(metrics[name]) == 10, name)
    if "clean60_unseen_h1" in grade:
        c = grade["clean60_unseen_h1"]
        if "per_case" in c:
            rows = indexed(c["per_case"], 30)
            require(rows.keys() == universe["clean"], "Clean ID mismatch")
            clean = {k:r["grade"]["complete_ok"] for k,r in rows.items()}
        else:
            misses = indexed(c["misses"], 30-c["exact"])
            require(misses.keys() <= universe["clean"], "unknown Clean miss")
            clean = {k:k not in misses for k in universe["clean"]}
        require(sum(clean.values()) == c["exact"], "Clean grade drift")
        metrics["clean"] = clean
    if "ordinary_30" in grade:
        ord_grade = grade["ordinary_30"]
        misses = indexed(ord_grade["misses"], 18-ord_grade["verifiable_exact"])
        require(misses.keys() <= universe["ordinary"], "unknown ordinary miss")
        metrics["ordinary"] = {k:k not in misses for k in universe["ordinary"]}
    return metrics, sorted(rescue)


def raw_panel(folder, stem, shard, names, universe, hashes):
    stocks = {}
    prefix = "eval_"+shard if shard.startswith("cr_") else stem
    cutoffs = {n:{} for n in names}
    for panel, ids in universe.items():
        suffix = dict(clean="clean60_h1", ordinary="ord30").get(panel, panel)
        path = folder / f"{prefix}_{suffix}_responses.json"
        if not path.exists() and (stem == "xray" or stem == "v_subspace" and panel == "clean"):
            continue
        data = read(path)
        hashes[str(path.relative_to(ROOT))] = digest(path.read_bytes())
        require(data.keys() == names, f"unexpected arms: {path.name}")
        for name, payload in data.items():
            cases = payload["cases"]
            require(cases.keys() == ids, f"{name}: {panel} responses mismatch")
            cutoffs[name][panel] = sum(r["stopped_limit"] for r in cases.values())
            if name == "samecard_stock":
                stocks.update({panel+":"+k:r["content"] for k,r in cases.items()})
    return stocks, cutoffs


def stop_for(doc, tag, folder):
    if tag.startswith("samecard_"):
        return "comparator"
    if tag == "S2a":
        return "step_1_readout"
    if tag == "S2b":
        tag = "S2"
    for key, meta in doc.get("solve_summary", doc).items():
        label = key.split("_")[0]+("_fixed" if "_fixed_" in key else "")
        if label != "arm"+tag or not isinstance(meta, dict):
            continue
        if tag in ("B3", "B4"):
            corrected = read(folder / "solve_summary_erratum.json")
            row = corrected["corrections"][tag]
            require(corrected["source_sha256"] == digest((folder / "solve_summary.json").read_bytes())
                    and row["steps"] == meta["n_steps"] == 2 and meta["stop_reason"] == row["recorded"]
                    and row["time_deficit_sq"] == meta["steps"][-1]["time_deficit_sq"]
                    and row["spread"] == doc["solve_summary"]["symbolic_half0_axis_metrics"]["live_time_natural_var"]
                    and row["time_deficit_sq"] > row["spread"], "erratum mismatch")
            require(row["corrected"] == "step_budget_exhausted", "unexpected correction")
            return row["corrected"]
        reason = meta.get("stop_reason", "fixed intervention / no iterative receipt")
        if reason == "bf16_nonlinear_objective_converged":
            return "historical_objective_plateau"
        return reason
    return "fixed intervention / no separate stop receipt"


def registry():
    study = ROOT/"studies/04-round-2-overlap"
    families = read(study/"run-families.json")
    runs = {}
    for path in sorted((study/"runs").glob("*/declaration.json")):
        name = path.parent.name
        declaration = read(path)
        result = path.with_name("result.json")
        outcome = read(result) if result.exists() else {}
        require(isinstance(outcome,dict), f"{name}: invalid result")
        signal = outcome.get("final_stop_signal")
        reason = signal.get("stop_reason") if isinstance(signal,dict) else None
        review = declaration.get("whole_build_review")
        runs[name] = dict(family=families[name], kind="registered",
                          declaration_sha256=digest(path.read_bytes()),
                          recorded_review_sha256=review.get("sha256") if isinstance(review,dict) else None,
                          result_sha256=digest(result.read_bytes()) if result.exists() else None,
                          status="result recorded" if result.exists() else "no top-level result",
                          stop_kind=reason or outcome.get("stop_reason"),
                          model_sha256=declaration.get("model_sha256"),
                          checkpoint_sha256=outcome.get("best_model_sha256"))
    require(runs.keys()==families.keys(), "run inventory mismatch")
    packets = read(study/"development-packets.json")
    for name,packet in packets.items():
        folder = DEV/name
        file = folder/packet["artifact"]
        decl = folder/"declaration.json"
        require(packet["declaration_timing"] == ("prospective" if decl.is_file() else
                "retrospective_exploratory"), f"declaration inventory: {name}")
        packet["artifact_sha256"] = digest(file.read_bytes())
        packet["declaration_sha256"] = digest(decl.read_bytes()) if decl.exists() else None
    aliases = {}
    for group in ("C", "B"):
        folder = DEV / ("2026-12-" + PACKETS[group][0])
        primary = folder / packets[folder.name]["artifact"]
        alias = folder / "dual_four_mate_and_hub3_graded_summary.json"
        sha = digest(alias.read_bytes())
        require(sha == packets[folder.name]["artifact_sha256"], f"alias drift: {alias}")
        aliases[str(alias.relative_to(ROOT))] = dict(
            historical_alias_of=str(primary.relative_to(ROOT)), sha256=sha)
    return dict(runs=runs, packets=packets, aliases=aliases)


def harmony(specs, cohort, cross, hashes):
    """Registered comparisons, distinct from the exploratory 150-case shards."""
    def source(path):
        hashes[str(path.relative_to(ROOT))] = digest(path.read_bytes())
        return read(path)

    run = source(ROOT / "studies/04-round-2-overlap/runs/layerwise-harmony-clean60-v1/result.json")
    step, = [r for r in run["steps"] if r["pass_idx"] == run["best_step"]]
    baseline = source(DEV / "2026-12-01-layerwise-harmony-v1-eval/summary.json")
    h1 = baseline["clean60_greedy_diagnostic"]["half1_unseen_all_30"]
    v1 = dict(inside=step["res_inside"], total=step["res_total"], stock=h1["stock_greedy_complete"],
              score=h1["edited_greedy_complete"], n=h1["n"])
    doc = source(specs / "summary.json")
    panels = doc["cross_domain_90_prompts"]

    def p2(name):
        panel = panels[name]["physics_p2_1792"]
        cases = indexed(panel["problems"], 16)
        require({"p2__"+k for k in cases} <= cross.keys(), "v6 P2 ID mismatch")
        flags = {k:r["exact"] for k,r in cases.items()}
        require(sum(flags.values()) == panel["exact_of_16"], "v6 P2 total")
        return flags

    rows = {}
    stock_p2 = p2("samecard_stock")
    for which, role in (("best","selected"), ("final","terminal")):
        step = doc[which+"_step"]
        label = f"{which}_pass{step}"
        tag = f"P{step}"
        clean = indexed([r for r in doc["clean60_per_case_"+which] if r["half"] == 1], 30)
        require(clean.keys() == cohort.keys(), "v6 Clean ID mismatch")
        comparison = paired(*({k:r[kind+"_grade"]["complete_ok"] for k,r in clean.items()}
                              for kind in ("stock","edited")))
        summary = doc["clean60_greedy_diagnostic_"+which]["half1_unseen_all_30"]
        require((comparison["stock"], comparison["score"]) ==
                (summary["stock_greedy_complete"], summary["edited_greedy_complete"]), "v6 Clean total")
        tube = doc["unseen_clean60_half1_manifold_tube"][doc["arm_prefix"]+"_"+label]
        raw = paired(stock_p2, p2(label))
        key = "v6/"+tag
        require(key not in rows, f"duplicate arm: {key}")
        rows[key] = dict(group="v6", shard="v6", tag=tag, arm=label, stock="samecard_stock",
                         role=role, closure_pct=tube["unseen_half1_median_tube_excess_closed_pct"],
                         right_drift=tube["unseen_half1_right_step_rms_over_turn"],
                         metrics=dict(clean=comparison, p2_raw=raw, p2=raw), rescued_ids=[],
                         override=None, stop=role+" pass", clean_total=comparison["score"])
    return v1, rows


def build():
    specs = DEV / "2026-12-13-track1d-v6-stock-zero-dz-eval"
    cross = indexed(read(specs/"cross90_cases.json"), 90)
    ord_cases = indexed(read(specs/"ord30_cases.json"), 30)
    verifiable = {k for k,r in ord_cases.items() if r.get("expected") or k in
                  {"gen-arithmetic","gen-algebra","gen-logic","gen-factual","gen-coding","gen-physics-different"}}
    require(len(verifiable) == 18, "ordinary scope")
    ref = read(DEV/"2026-12-14-dual-four-mate-and-hub3/eval_cr_shard1_summary.json")
    cohort = indexed(ref["clean60_unseen_h1"]["samecard_stock"]["clean60_unseen_h1"]["per_case"], 30)
    inventory = read(INVENTORY)
    stocks, hashes = {}, {}
    v1, rows = harmony(specs, cohort, cross, hashes)
    for group, (packet, stem) in PACKETS.items():
        folder = DEV / ("2026-12-"+packet)
        path = folder / (stem+"_graded_summary.json")
        doc = read(path)
        hashes[str(path.relative_to(ROOT))] = digest(path.read_bytes())
        arms = doc.get("graded_150_panel_arms") or doc["graded_120_panel_arms"]
        controls = doc.get("graded_stock_by_shard") or {"samecard_stock__"+group:arms["samecard_stock"]}
        for control, base in controls.items():
            shard = base.get("shard_id", group)
            require(control == "samecard_stock__"+shard and shard not in stocks, "Stock identity")
            subset = {k:v for k,v in arms.items() if v.get("shard_id", group) == shard}
            subset["samecard_stock"] = base
            universe = dict(cross90=set(cross), clean=set(cohort))
            if stem != "xray":
                universe["ordinary"] = set(ord_cases)
            stocks[shard], cutoffs = raw_panel(folder, stem, shard, subset.keys(), universe, hashes)
            universe["ordinary"] = verifiable
            stock, _ = endpoints(base, universe)
            for name, grade in subset.items():
                parent = COMPARATORS.get(name)
                if name.startswith("samecard_"):
                    require(parent or name == "samecard_stock", f"unbound comparator: {name}")
                    tag = "samecard_arm"+parent if parent else name
                else:
                    tag = name.removeprefix("arm").split("_")[0]
                if "_fixed_" in name:
                    tag += "_fixed"
                key = shard+"/"+name
                metric, rescue = endpoints(grade, universe)
                clean = metric.get("clean", {})
                require(all(k in stock or (stem == "xray" and k == "clean") for k in metric), name)
                require(key not in rows, f"duplicate arm: {key}")
                overrides = inventory["overrides"]
                checkpoint = overrides[parent] if parent else overrides.get(tag)
                rows[key] = dict(group=group, shard=shard, stock=control, arm=name, tag=tag,
                    metrics={k:paired(stock[k],v) for k,v in metric.items() if k in stock},
                    clean_total=sum(clean.values()) if clean else None,
                    original_right=sum(v and cohort[k]["cohort_correct"] for k,v in clean.items()) if clean else None,
                    original_wrong=sum(v and not cohort[k]["cohort_correct"] for k,v in clean.items()) if clean else None,
                    parent_override=parent, parent_sha256=checkpoint["sha256"] if parent else None,
                    rescued_ids=rescue, cutoffs=cutoffs[name], stop=stop_for(doc, tag, folder),
                    override=None if not checkpoint else dict(sha256=checkpoint["sha256"],
                        tensors=len(checkpoint["tensors"]), eligible=checkpoint["eligible"], changed=checkpoint["changed"]))
        require(all(v.get("shard_id", group) in stocks and v.get("shard_id",group)+"/"+k in rows
                    for k,v in arms.items()), "unpaired arm")
    reference = stocks["cr_shard1"]
    parity = {}
    for sid, mapping in stocks.items():
        require(mapping.keys() <= reference.keys(), sid)
        parity[sid] = dict(n=len(mapping), equal=sum(v == reference[k] for k,v in mapping.items()),
                           ordered_content_sha256=digest(canonical(mapping).encode()), token_ids="not recorded")
    return dict(schema="paired-evidence/2", harmony_v1=v1, registry=registry(), source_hashes=hashes, stock_vs_cr_shard1=parity, arms=rows,
                stock_model=inventory["stock_sha256"], inventory_sha256=digest(INVENTORY.read_bytes()),
                panel_sha256=digest((specs/"cross90_cases.json").read_bytes()))


def markdown(data):
    lines = ["# December 14 · Paired evidence replay", "",
        "Supplied decisions, not new grading. k/g/l = kept/gained/lost; Stock = k+l, arm = k+g, net = g−l.",
        "Fit-withheld but repeatedly inspected development panels. Clean is final-field exact, not whole-chain repair. "
        "X-Ray Clean has no same-card baseline; V uses the complement of recorded misses. Ordinary checks 18/30. "
        "P2 adjustment rescues dollar formatting only; IDs, cutoffs, per-case transitions and source hashes are in the companion JSON.",
        "Harmony v6 uses its own supplied Stock and raw P2 decisions (no rescues); dashes are unreported.",
        "", "| Shard / arm | Clean /30 [k/g/l] | P2 raw → adjusted /16 [k/g/l] | Symbolic /24 [k/g/l] | Both /12 | DNA /10 | Time /24 | Tensors · changed/eligible BF16 | Stop |",
        "|---|---|---|---|---|---|---|---|---|"]
    for key, row in sorted(data["arms"].items()):
        m, o = row["metrics"], row["override"]
        def cell(k):
            if k not in m:
                return str(row["clean_total"]) if k == "clean" and row["clean_total"] is not None else "—"
            return str(m[k]["score"])+" ["+"/".join(map(str,m[k]["kgl"]))+"]"
        scope = f'{o["tensors"]} · {o["changed"]:,}/{o["eligible"]:,}' if o else "—"
        lines.append(f'| {key} | {cell("clean")} | {m["p2_raw"]["score"]} → {cell("p2")} | {cell("symbolic")} | '
                     f'{m["both_correct"]["score"] if "both_correct" in m else "—"} | {cell("dna")} | {cell("time")} | {scope} | {row["stop"]} |')
    lines += ["", "Replay parents (SHA-256 of BF16 override, not an installed checkpoint):", ""]
    for key,row in sorted(data["arms"].items()):
        if row.get("parent_override"):
            lines.append(f'- {key} → {row["parent_override"]}: {row["parent_sha256"]}')
    lines += ["", "Stock vs cr_shard1, exact decoded content only (no token IDs): " +
              ", ".join(f'{k} {v["equal"]}/{v["n"]}' for k,v in sorted(data["stock_vs_cr_shard1"].items()))+".",
              "", "S5: 3/538 tensors; 10,191,937/≈5.1B changed values (≈0.20%). "
              "B3 and B4 exhausted two GN steps. Fixed doses and scalar spreads are not canonical trace stops."]
    return "\n".join(lines)+"\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = build()
    for ext, text in ((".json", canonical(data)), (".md", markdown(data))):
        path = OUT.with_suffix(ext)
        if args.write:
            path.write_bytes(text.encode())
        else:
            require(path.read_bytes() == text.encode(), f"{path.name}: replay differs")
    print(f'{len(data["arms"])} shard/arm rows; stored grades replayed, token parity unavailable')


if __name__ == "__main__":
    main()
