# December 14 · Paired evidence replay

Supplied decisions, not new grading. k/g/l = kept/gained/lost; Stock = k+l, arm = k+g, net = g−l.
Fit-withheld but repeatedly inspected development panels. Clean is final-field exact, not whole-chain repair. X-Ray Clean has no same-card baseline; V uses the complement of recorded misses. Ordinary checks 18/30. P2 adjustment rescues dollar formatting only; IDs, cutoffs, per-case transitions and source hashes are in the companion JSON.
Harmony v6 uses its own supplied Stock and raw P2 decisions (no rescues); dashes are unreported.

| Shard / arm | Clean /30 [k/g/l] | P2 raw → adjusted /16 [k/g/l] | Symbolic /24 [k/g/l] | Both /12 | DNA /10 | Time /24 | Tensors · changed/eligible BF16 | Stop |
|---|---|---|---|---|---|---|---|---|
| Q/armQ1_PostBank_Q20to26_NoRAnchor | 20 [7/13/0] | 10 → 11 [9/2/0] | 4 [3/1/3] | 1 | 4 [2/2/1] | 17 [14/3/3] | 7 · 12,778,879/25,165,824 | wrong_deficit_inside_clean_natural_spread |
| Q/armQ2_PrePost_Q13to26_WithRAnchor | 19 [6/13/1] | 9 → 11 [8/3/1] | 8 [4/4/2] | 2 | 4 [3/1/0] | 19 [16/3/1] | 14 · 17,616,027/53,477,376 | wrong_deficit_inside_clean_natural_spread |
| Q/armQ3_PostBank_Q20to26_WithRAnchor | 20 [7/13/0] | 9 → 9 [7/2/2] | 5 [5/0/1] | 1 | 4 [2/2/1] | 17 [15/2/2] | 7 · 12,589,103/25,165,824 | wrong_deficit_inside_clean_natural_spread |
| Q/armQ4_PostBank_Q20to26_RAnchor_plus_StarRDropInv | 20 [6/14/1] | 11 → 11 [9/2/0] | 8 [4/4/2] | 1 | 4 [2/2/1] | 19 [15/4/2] | 7 · 15,463,141/25,165,824 | historical_objective_plateau |
| Q/armQ5_PostBank_Q20to26_RAnchor_plus_Retain20to26WO | 20 [7/13/0] | 10 → 10 [7/3/2] | 5 [4/1/2] | 1 | 5 [2/3/1] | 18 [15/3/2] | 10 · 14,550,227/37,748,736 | fixed intervention / no iterative receipt |
| Q/samecard_armV2_Q13to26_NoRAnchor | 19 [5/14/2] | 11 → 12 [9/3/0] | 9 [5/4/1] | 3 | 6 [3/3/0] | 16 [14/2/3] | 14 · 17,986,917/53,477,376 | comparator |
| Q/samecard_stock | 7 [7/0/0] | 9 → 9 [9/0/0] | 6 [6/0/0] | 1 | 3 [3/0/0] | 17 [17/0/0] | — | comparator |
| V/armV1a_pureStock_ZeroExt_blocker_unblock_18to26WO | 17 [7/10/0] | 5 → 5 [5/0/4] | 7 [3/4/3] | 1 | 1 [0/1/4] | 16 [12/4/5] | 6 · 3,784,855/25,165,824 | fixed intervention / no separate stop receipt |
| V/armV1b_pureStock_RetainExt_blocker_unblock_18to26WO | 16 [7/9/0] | 6 → 6 [6/0/3] | 11 [5/6/1] | 3 | 6 [2/4/2] | 20 [15/5/2] | 6 · 3,788,431/25,165,824 | fixed intervention / no separate stop receipt |
| V/armV2_pureStock_relinearized_WQ_13to26_zeroWO_zeroFFN | 19 [5/14/2] | 12 → 13 [9/4/0] | 8 [3/5/3] | 1 | 4 [3/1/1] | 18 [14/4/3] | 14 · 17,986,917/53,477,376 | wrong_deficit_inside_clean_natural_spread |
| V/armV3_pureStock_blockJacobi_relinearized_WQ_WO_13to26 | 18 [6/12/1] | 10 → 11 [8/3/1] | 6 [4/2/2] | 2 | 2 [2/0/2] | 18 [16/2/1] | 28 · 20,444,187/106,954,752 | wrong_deficit_inside_clean_natural_spread |
| V/armV4a_O_Only_Tube13to19O_plus_Retain20to26O_zeroWQ_zeroFFN | 0 [0/0/7] | 0 → 0 [0/0/9] | 0 [0/0/6] | 0 | 0 [0/0/4] | 0 [0/0/17] | — | fixed intervention / no iterative receipt |
| V/armV4a_fixed_O_Only_TurnTube13to19O_plus_Retain20to26O | 0 [0/0/7] | 0 → 0 [0/0/9] | 0 [0/0/6] | 0 | 0 [0/0/4] | 1 [1/0/16] | — | fixed intervention / no iterative receipt |
| V/armV4b_Tube13to19O_Retain20to26O_plus_residual_WQ13to26_zeroFFN | 0 [0/0/7] | 0 → 0 [0/0/9] | 0 [0/0/6] | 0 | 0 [0/0/4] | 0 [0/0/17] | — | historical_objective_plateau |
| V/armV4b_fixed_TurnTube13to19O_Retain20to26O_plus_residual_WQ13to26 | 0 [0/0/7] | 0 → 0 [0/0/9] | 1 [0/1/6] | 0 | 1 [0/1/4] | 5 [2/3/15] | — | wrong_deficit_inside_clean_natural_spread |
| V/samecard_stock | 7 [7/0/0] | 9 → 9 [9/0/0] | 6 [6/0/0] | 1 | 4 [4/0/0] | 17 [17/0/0] | — | comparator |
| cr_frontA/armC1a_V1bRetain_then_Hub3_Q23to25_Step1 | 17 [6/11/1] | 6 → 6 [6/0/3] | 10 [6/4/0] | 3 | 4 [2/2/1] | 20 [16/4/1] | 9 · 11,947,378/37,748,736 | reached_explicit_step_1_dose |
| cr_frontA/armC1b_V1bRetain_then_Hub3_Q23to25_DualStarRA | 21 [7/14/0] | 9 → 9 [7/2/2] | 8 [5/3/1] | 2 | 5 [1/4/2] | 20 [15/5/2] | 9 · 13,776,569/37,748,736 | wrong_deficit_inside_clean_natural_spread |
| cr_frontA/armC2_V1bRetain_then_PostBank_Q20to26_DualStarRA | 21 [7/14/0] | 6 → 6 [6/0/3] | 8 [5/3/1] | 1 | 5 [0/5/3] | 21 [16/5/1] | 13 · 19,031,513/50,331,648 | wrong_deficit_inside_clean_natural_spread |
| cr_frontA/armC3_S5Hub3DualRA_then_Post20_Retain | 21 [5/16/2] | 13 → 13 [8/5/1] | 7 [4/3/2] | 1 | 3 [1/2/2] | 15 [13/2/4] | 6 · 12,090,495/25,165,824 | fixed intervention / no iterative receipt |
| cr_frontA/samecard_armV1b_Retain | 14 [6/8/1] | 5 → 5 [5/0/4] | 9 [4/5/2] | 1 | 5 [2/3/1] | 20 [15/5/2] | 6 · 3,788,431/25,165,824 | comparator |
| cr_frontA/samecard_stock | 7 [7/0/0] | 9 → 9 [9/0/0] | 6 [6/0/0] | 1 | 3 [3/0/0] | 17 [17/0/0] | — | comparator |
| cr_frontB/armB1_Sym_PostBank_Q20to26_OpFork | 12 [5/7/2] | 5 → 5 [4/1/5] | 8 [5/3/1] | 3 | 3 [3/0/0] | 18 [16/2/1] | 7 · 13,162,005/25,165,824 | symbolic_deficits_inside_clean_natural_spread |
| cr_frontB/armB2_Sym_Hub3_Q23to25_OpFork | 14 [5/9/2] | 3 → 4 [4/0/5] | 10 [5/5/1] | 4 | 3 [2/1/1] | 19 [16/3/1] | 3 · 9,084,908/12,582,912 | symbolic_deficits_inside_clean_natural_spread |
| cr_frontB/armB3_Sym_PostBank_Q20to26_CoupledOpTime_FourMate | 11 [5/6/2] | 4 → 4 [4/0/5] | 15 [6/9/0] | 6 | 3 [2/1/1] | 20 [16/4/1] | 7 · 12,151,672/25,165,824 | step_budget_exhausted |
| cr_frontB/armB4_MultiDomain_PhysS5_plus_SymCoupled_Q20to26 | 18 [5/13/2] | 12 → 12 [8/4/1] | 11 [5/6/1] | 3 | 3 [1/2/2] | 22 [16/6/1] | 7 · 14,687,037/25,165,824 | step_budget_exhausted |
| cr_frontB/samecard_stock | 7 [7/0/0] | 9 → 9 [9/0/0] | 6 [6/0/0] | 1 | 3 [3/0/0] | 17 [17/0/0] | — | comparator |
| cr_shard1/armS1_PostBank_Q20to26_Step1 | 19 [6/13/1] | 9 → 10 [8/2/1] | 5 [4/1/2] | 1 | 4 [2/2/1] | 17 [14/3/3] | 7 · 12,094,108/25,165,824 | reached_explicit_step_1_dose |
| cr_shard1/armS2a_Hub3_Q23to25_Step1 | 20 [6/14/1] | 11 → 11 [7/4/2] | 8 [4/4/2] | 1 | 5 [3/2/0] | 18 [15/3/2] | 3 · 8,137,540/12,582,912 | step_1_readout |
| cr_shard1/armS2b_Hub3_Q23to25_Spread | 20 [6/14/1] | 8 → 9 [7/2/2] | 8 [4/4/2] | 2 | 4 [2/2/1] | 16 [14/2/3] | 3 · 8,904,065/12,582,912 | wrong_deficit_inside_clean_natural_spread |
| cr_shard1/samecard_stock | 7 [7/0/0] | 9 → 9 [9/0/0] | 6 [6/0/0] | 1 | 3 [3/0/0] | 17 [17/0/0] | — | comparator |
| cr_shard2/armS3_PostBank_Q20to26_RAnchor_DualStarRA | 20 [6/14/1] | 12 → 12 [8/4/1] | 6 [2/4/4] | 1 | 2 [1/1/2] | 16 [12/4/5] | 7 · 15,635,537/25,165,824 | wrong_deficit_inside_clean_natural_spread |
| cr_shard2/armS4_PostBank_Q20to26_NoPassiveR_DualStarRA | 21 [6/15/1] | 12 → 13 [8/5/1] | 7 [3/4/3] | 1 | 2 [1/1/2] | 17 [13/4/4] | 7 · 15,679,794/25,165,824 | wrong_deficit_inside_clean_natural_spread |
| cr_shard2/armS5_Hub3_Q23to25_DualStarRA | 21 [5/16/2] | 12 → 13 [8/5/1] | 5 [3/2/3] | 1 | 3 [1/2/2] | 18 [15/3/2] | 3 · 10,191,937/12,582,912 | wrong_deficit_inside_clean_natural_spread |
| cr_shard2/samecard_stock | 7 [7/0/0] | 9 → 9 [9/0/0] | 6 [6/0/0] | 1 | 3 [3/0/0] | 17 [17/0/0] | — | comparator |
| receiver/armF1_contrastive_fullcircuit_unblock_pureStock | 1 | 4 → 4 [1/3/8] | 9 [4/5/2] | 2 | 3 [1/2/2] | 19 [16/3/1] | — | fixed intervention / no separate stop receipt |
| receiver/armF2_receiver_wq_13to24_zeroWO_zeroFFN | 13 | 6 → 6 [4/2/5] | 7 [5/2/1] | 1 | 4 [2/2/1] | 19 [17/2/0] | — | fixed intervention / no iterative receipt |
| receiver/armF3_joint_wq13to24_plus_wo13to24_zeroFFN | 17 | 6 → 7 [5/2/4] | 6 [5/1/1] | 2 | 4 [3/1/0] | 17 [15/2/2] | — | fixed intervention / no iterative receipt |
| receiver/armF4_13to19O_plus_fullcircuit_cleanOrth_unblock | 18 | 7 → 7 [5/2/4] | 6 [3/3/3] | 1 | 2 [2/0/1] | 18 [15/3/2] | — | fixed intervention / no separate stop receipt |
| receiver/armF5_13to19O_plus_armD_late6_cleanOrth_unblock | 17 | 9 → 10 [6/4/3] | 9 [4/5/2] | 2 | 3 [2/1/1] | 18 [15/3/2] | — | fixed intervention / no separate stop receipt |
| receiver/samecard_stock | — | 9 → 9 [9/0/0] | 6 [6/0/0] | 1 | 3 [3/0/0] | 17 [17/0/0] | — | comparator |
| v6/P7 | 19 [5/14/2] | 6 → 6 [3/3/6] | — | — | — | — | — | selected pass |
| v6/P9 | 16 [5/11/2] | 8 → 8 [4/4/5] | — | — | — | — | — | terminal pass |
| xray/armA_13to19O_13to26F_noEarly_noLateO | 16 | 8 → 8 [3/5/6] | 8 [4/4/2] | 1 | 2 [1/1/2] | 19 [14/5/3] | — | fixed intervention / no separate stop receipt |
| xray/armB_only_7matrices_13to19O_zeroFFN | 17 | 9 → 10 [7/3/2] | 7 [4/3/2] | 1 | 4 [2/2/1] | 19 [15/4/2] | — | fixed intervention / no separate stop receipt |
| xray/armC_pure_stock_minus_half0_head_blockers | 1 | 4 → 4 [3/1/6] | 11 [6/5/0] | 4 | 4 [2/2/1] | 19 [15/4/2] | — | fixed intervention / no separate stop receipt |
| xray/armD_13to19O_plus_late_blocker_removal | 5 | 9 → 9 [4/5/5] | 8 [4/4/2] | 1 | 2 [1/1/2] | 20 [15/5/2] | — | fixed intervention / no separate stop receipt |
| xray/armE_pure_stock_minus_head_and_lateFFN_blockers | 1 | 4 → 4 [3/1/6] | 11 [6/5/0] | 4 | 4 [2/2/1] | 19 [15/4/2] | — | fixed intervention / no separate stop receipt |
| xray/samecard_stock | — | 9 → 9 [9/0/0] | 6 [6/0/0] | 1 | 3 [3/0/0] | 17 [17/0/0] | — | comparator |

Replay parents (SHA-256 of BF16 override, not an installed checkpoint):

- Q/samecard_armV2_Q13to26_NoRAnchor → V2: 3d74471b58583c292e116830445288865f357ee79bb48554d5be22ee2a40899c
- cr_frontA/samecard_armV1b_Retain → V1b: b59a184328fabb84c1f49c043c098ad78e660b8ee8ca349cae6f1f0a3d4d18b9

Stock vs cr_shard1, exact decoded content only (no token IDs): Q 150/150, V 101/120, cr_frontA 150/150, cr_frontB 150/150, cr_shard1 150/150, cr_shard2 150/150, receiver 90/90, xray 90/90.

S5: 3/538 tensors; 10,191,937/≈5.1B changed values (≈0.20%). B3 and B4 exhausted two GN steps. Fixed doses and scalar spreads are not canonical trace stops.
