"""Print the entire primary depth profile, not a favorable subset of blocks."""
import json
from pathlib import Path
import sys
p=Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parent
s=json.loads((p/"result.json").read_bytes())["prediction_vs_result"]
def med(x):return f"{x[1]:+.3f}"
lines=["# Native CPU relationship measurements","",
       "Each entry is the median over the eight histories. Signed values are differences of pair cosines (changed operating point minus original). Positive means more aligned; a sign change of the cosine itself is a stronger claim. Energy is the change in net branch-response squared length missed by using just the new individual lengths, divided by the sum of those squared lengths.",""]
for sig,desc in (("full_195","Full 195 mute"),("depth","Native depth edge")):
    lines+=["## Remove only 195’s denominator term: "+desc,"",
            "| Block | Attention–FFN | Attention–per-layer | FFN–per-layer | Direction-only energy | Attention–FFN, fixed entry | Direction-only energy, fixed entry |",
            "|---:|---:|---:|---:|---:|---:|---:|"]
    for l in range(21,35):
        data=s["path"]["remove_195"][sig];a=data["path"][str(l)];f=data["fixed_entry"][str(l)]
        cols=[med(a["pairs"][k]["change"]) for k in ("attn_ffn","attn_per","ffn_per")]
        cols += [med(a["directions_only_net_squared_over_solo"]),med(f["pairs"]["attn_ffn"]["change"]),med(f["directions_only_net_squared_over_solo"])]
        lines.append("| "+str(l)+" | "+" | ".join(cols)+" |")
    lines+=[""]
lines+=["## Identical two-vector challenges at block 21","",
        "Mixed = length of the part not predicted by adding the two measured single responses, as a percentage of their summed lengths. Residual = changed mixed vector after removing its best projection along the old mixed direction, in the same units. A large relative rotation of a tiny interaction is not a large effect.","",
        "| Prior probe | Receiver | Arithmetic | Mixed before | Mixed after | Residual | Change in angle measure (cosine of the two single responses) |",
        "|---|---|---|---:|---:|---:|---:|"]
for sig in ("full_195","depth"):
    for rec in ("ffn21","per_layer21"):
        for mode in ("native","smooth","bf16_operands"):
            v=s["fixed_pair_receivers"]["/".join(("remove_195",sig,rec,mode))]
            lines.append(f'| {sig} | {rec} | {mode} | {100*v["before"]["mixed_over_solos"][1]:.2f}% | {100*v["after"]["mixed_over_solos"][1]:.2f}% | {100*v["irreducible_mixed_direction_over_new_solos"][1]:.2f}% | {med(v["cos_change"])} |')
lines+=["","[All conditions and min/median/max](result.json) · [Each endpoint, including the full Gram matrices](path-geometry.json)"]
with (p/"tables.md").open("x") as fp: fp.write("\n".join(lines)+"\n")
