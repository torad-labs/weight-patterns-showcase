"""Reduce all eight endpoints and all physical edges; no selection or thresholds."""
import json
import math
import statistics
import sys
from pathlib import Path

def bounds(v):
    x=list(v)
    return {"min":min(x),"median":statistics.median(x),"max":max(x)}

def main(folder):
    m=json.loads((folder/"measurements.json").read_text())
    summary={};edges={}
    for j,arms in m["structural"].items():
        k={}
        for label,rows in arms.items():
            k[label]={q:bounds(row[q] for row in rows.values()) for q in
              ("other_write_multiplier","delta_merge_l2","delta_merge_over_base_write",
               "branch_norm_ratio","merge_angle_deg","end_of_block_angle_deg","next_normed_angle_deg",
               "next_normed_relative_change","matched_norm_radial_only_next_change","gate_changed_signs")}
        k["denom_over_direct"]={q:bounds(arms["denom_removed"][i][q]/arms["write_muted"][i][q] for i in arms["intact"])
                                for q in ("delta_merge_l2","merge_angle_deg","next_normed_relative_change")}
        suffix=m["suffix"][j].values()
        k["suffix_denominator_gain_range"]=[min(x["other_gain_without_term"]["min"] for x in suffix),
                                             max(x["other_gain_without_term"]["max"] for x in suffix)]
        summary[j]=k
        edges[j]={}
        for e,rec in m["natural_swaps"][j].items():
            record={}
            for mode,x in rec.items():
                native=x["native_total_delta_mean_square"]
                record[mode]={f:x[f] for f in ("raw_square_A","raw_square_B","change_raw_sq_percent",
                    "change_other_sum_sq_percent","native_total_delta_mean_square","cpu_total_delta_mean_square",
                    "native_anchored_raw_denom","native_emitted","native_remainder","native_share_A","native_share_B",
                    "native_anchored_raw_fraction","native_denom_share_swap_fraction","cpu_raw_denom","cpu_other_changes")}
                record[mode]["cpu_raw_over_cpu_total"]=x["cpu_raw_denom"]/x["cpu_total_delta_mean_square"]
                record[mode]["delta_cpu_minus_native"]=x["cpu_total_delta_mean_square"]-native
            record["response_with_denom_removed"]=m["paired_response"][j][e]["denom_removed"]
            record["response_with_write_muted"]=m["paired_response"][j][e]["write_muted"]
            edges[j][e]=record
    p=m["native_cpu_calibration"]
    replay={s:{"branch_relative_error":bounds(v["endpoint_branch_rel_err"].values()),
               "turn_edge_relative_error":bounds(row["change_over_old"] for row in v["native_turn_edge_rel_err"].values()),
               "turn_edge_cosine":bounds(row["cos"] for row in v["native_turn_edge_rel_err"].values()),
               "max_share_1207_discrepancy_abs":max(abs(x["from_cpu_raw"]-x["from_archive_write"]) for x in v["raw_and_native_epsilon_inclusive_shares"]["1207"].values())}
            for s,v in p.items()}
    result={"prediction_vs_result":{"structural":summary,"natural":edges},"failures_only":m["invariants"],
            "what_this_changes":"Distinguish independent denominator and emitted-value paths, and an absolute raw-square swap from replacing a normalized share. For the size and direction of these effects see the measurements, including both precision readings. No behavioral outcome was measured.",
            "calibration":replay,"exp_scope":"Native-boundary algebra and local CPU replay only; no model or GPU intervention."}
    with (folder/"result.json").open("x") as f:json.dump(result,f,indent=1,allow_nan=False); f.write("\n")

if __name__=="__main__":main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
