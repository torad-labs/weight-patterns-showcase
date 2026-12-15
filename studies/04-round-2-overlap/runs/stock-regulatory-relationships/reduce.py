"""Summarize each condition without choosing favorable endpoints, heads or arithmetic."""
import json
from pathlib import Path
import sys
import numpy as np
from collections import Counter
def read(p):return json.loads(p.read_bytes())
def bounds(xs):
    x=np.array([v for v in xs if v is not None],dtype=float)
    return [float(x.min()),float(np.median(x)),float(x.max())] if x.size else None
def summary_vec(xs):
    return {k:bounds(x[k] for x in xs) for k in ("ratio","cosine","nonparallel_over_old")}

def main(root):
    c,d,s=[read(root/(k+".json")) for k in ("census","drivers","sensitivity")]
    rows=c["census"]; w=Counter(x["raw_winner"] for x in rows)
    C={"raw_winner_counts":dict(w),"raw_winner_is_quietest_layers":[r["layer"] for r in rows if r["raw_winner"] in r["quietest_post"]],
       "zero_counts_by_type":{k:sum(r[k] for r in rows) for k in ("zero_down_rows","zero_query_cols","zero_post_gains","zero_query_input_gains")},
       "known_rows":{},"neighbor_controls":{}}
    for j in ("1207","195"):
        coords=[r["coordinates"][j] for r in rows]
        C["known_rows"][j]={"raw_winner_layers":[r["layer"] for r in rows if r["raw_winner"]==int(j)],
            "smallest_gain_layers":[r["layer"] for r in rows if int(j) in r["quietest_post"]],
            "strongest_composite_query_layers":[r["layer"] for r in rows if r["max_effective_query_col"]==int(j)],
            "source20_receiver21":coords[20],"summaries":{k:bounds(v[k] for v in coords if k in v) for k in coords[20]}}
    for k,views in c["compare_offsets"].items():
        C["neighbor_controls"][k]={v:{"adjacent":arr[0],"other_circular_pairings":bounds(arr[1:]),
                    "number_other_larger":sum(a>arr[0] for a in arr[1:])} for v,arr in views.items()}
    wins=c["raw_winner_to_query_rank_by_circular_shift"]
    C["winner_query_rank_adjacent_vs_other_shift_medians"]=[float(np.median(wins["0"])),
                    bounds(np.median(v) for k,v in wins.items() if k!="0")]
    D={"incoming":d["incoming_coordinate"],"individual_winners":d["highest_individually"],
       "incoming_fraction":bounds(d["input_fraction"]),"emitted_fraction":bounds(d["input_emitted_energy_fraction"]),
       "gain":d["input_ffn_gain"],"other_input_multiplier":bounds(d["denominator_only_other_multiplier"]),
       "common_suffix_positions":d["common_suffix_length"],
       "suffix_wins":{i:v["incoming_wins_positions"] for i,v in d["suffix"].items()},"arithmetic":{}}
    for m,rec in d["arithmetic"].items():
        M={"native_write_relative_error":bounds(rec["base_native_write_relative_error"]),"coordinate":{}}
        for j,o in rec["outgoing"].items():
            native=rec["inputs"]["intact"]["per_coordinate"][j]; top=o["largest_units"][0]
            K={"largest_unit":top["unit"],"case_winners":o["top_unit_per_case"],
               "half_abs_mass_n_units":bounds(o["half_absolute_mass_n_units"]),
               "top_fraction_of_net":bounds(top["fraction_of_net"]),"top_fraction_of_absolute":bounds(top["fraction_of_absolute"]),
               "top5_fraction_of_net":bounds(np.sum([x["fraction_of_net"] for x in o["largest_units"]],axis=0)),
               "cancellation_abs_over_net":bounds(o["cancellation_abs_sum_over_abs_net"]),
               "baseline_denom_share":bounds(native["eps_denom_share"]),
               "top_muted_own_denom_share":bounds(o["top_unit_muted"]["per_coordinate"][j]["eps_denom_share"]),
               "same_unit_muted_other_shares":{other:bounds(a["eps_denom_share"]) for other,a in o["top_unit_muted"]["per_coordinate"].items()},
               "top_unit_factors":{path:{"biggest_input":f["largest_by_mean_absolute_value"][0]["input"],
                    "half_absolute_mass_n_inputs":bounds(f["half_absolute_mass_n_inputs"]),
                    "selected_input_fraction_of_signed_factor":bounds(np.asarray(f["selected_input_contribution"])/f["signed_sum"])}
                                     for path,f in o["top_unit_input_factors"].items()},
               "edges":o["edges"],"input_arms":{}}
            for arm,row in rec["inputs"].items():
                x=row["per_coordinate"][j]
                K["input_arms"][arm]={"raw_ratio":bounds(np.asarray(x["raw"])/native["raw"]),
                    "denom_share":bounds(x["eps_denom_share"]),
                    "share_percentage_point_change":bounds(100*(np.asarray(x["eps_denom_share"])-native["eps_denom_share"])),
                    "whole_vector_nonparallel_over_base":bounds(row["nonparallel_over_base"])}
            M["coordinate"][j]=K
        D["arithmetic"][m]=M
    S={}
    for m,record in s["arithmetic"].items():
        S[m]={"head_epsilon_share_max":max(record["epsilon_share_max_by_head"]),
              "smooth_canceled_vs_computed_head_read":record["analytic_canceled_vs_calculated_Q_max_rel"],"coordinate":{}}
        for j,site in record["coordinates"].items():
            x={"prior_max_abs_delta_length_diff":site["old_record_max_abs_diff_in_direct_next_read_l2"]}
            for arm in ("removed","doubled"):
                vs=list(site[arm].values()); y={"rms_scalar":bounds(r["reciprocal_rms_ratio"] for r in vs),"response":{}}
                for signal in ("direct","depth","speed"):
                    rr=[z["response"][signal] for z in vs]
                    Y={k:summary_vec([r[k] for r in rr]) for k in ("Y","P","Z","A","Qraw","Q")}
                    Y["A_ratio_minus_rms_scalar"]=bounds(r["A"]["ratio"]-z["reciprocal_rms_ratio"] for r,z in zip(rr,vs))
                    Y["A_residual_after_rms_scalar"]=bounds(r["A"]["residual_after_rms_scalar_over_old"] for r in rr)
                    Y["fixed_Z_Q"]=summary_vec([r["same_delta_Z_in_both_receivers"]["Q"] for r in rr])
                    Y["head_median_ratio"]=[float(np.median([r["heads"][h]["ratio"] for r in rr])) for h in range(s["query_heads"])]
                    Y["head_median_nonparallel_over_old"]=[float(np.median([r["heads"][h]["nonparallel_over_old"] for r in rr])) for h in range(s["query_heads"])]
                    Y["base_head_relative_displacement_all"]=bounds(v for r in rr for v in r["baseline_relative_normalized_query_displacement_by_head"])
                    if m=="smooth":Y["tangent_Q"]=summary_vec([r["smooth_tangent"]["Q"] for r in rr])
                    y["response"][signal]=Y
                y["equal_weight_both_directions"]=summary_vec([z["physical_selectivity"]["both_equal_weight"] for z in vs])
                if m=="smooth":y["equal_weight_tangent"]=summary_vec([z["tangent_selectivity"]["both_equal_weight"] for z in vs])
                x[arm]=y
            S[m]["coordinate"][j]=x
    result={"scope":"Eight Stock prompt endpoints; four physical configurations, two wordings. Native boundaries plus CPU counterfactuals, not native perturbed runs.",
            "bounds_order":"minimum, median, maximum","prediction_vs_result":{"weights":C,"input_drivers":D,"receiving_sensitivity":S},
            "failures_only":{"native_perturbed_downstream_trace":"not captured","behavior":"not measured",
                             "scope_of_weight_census":"weight magnitude is not activation or evidence of training intent"},
            "what_this_changes":"Separates changes in common normalization scale, input directions and sensitivity of a fixed receiving transformation. See the run readout for which effects survived."}
    with (root/"result.json").open("x") as f:json.dump(result,f,indent=1,allow_nan=False);f.write("\n")
if __name__=="__main__":main(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent)
