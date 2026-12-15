# End-to-End Verification of `io-influence-path-localized` (`io-influence-path/6`), November 28, 2026

Independent post-run verification ([verify_localized.py](verify_localized.py), [verification.json](verification.json), [responses.json](responses.json)) of `studies/04-round-2-overlap/runs/io-influence-path-localized` (`model/io-influence-path-localized.gguf`, SHA-256 `3ad3827f7f2de6f35243a23b557afd1411ea333c5354bc678509d120d95acdab`). Neither `reserved-40b` nor any sealed no-fit panel was opened or touched; zero files under `studies/04-round-2-overlap/` were modified. Generated outputs are checked strictly as a post-hoc verification — never as a training loss, ridge selector, or stopping rule.

## 1. Code, Verifier, GGUF Binary, Raw `.f32`, and MLflow Checks

- **Unit & regression suite (`test_io_influence_path.py`):** `40 / 40` passed (`14.06 s`).
- **Round-2 method verifier (`verify_round2.py`):** `no drift`.
- **Whole-file 9.31 GB GGUF byte-by-byte audit vs `ORIGINAL_MODEL` (`25.63 s`):**
  - Exact size (`9,311,304,896` bytes) and SHA-256 (`3ad3827f7f2de6f35243a23b557afd1411ea333c5354bc678509d120d95acdab`).
  - `531 / 531` non-target tensors, `15,819,828` header/padding bytes, and `blk.0.attn_output.weight` (`0a`) have **`0` modified bytes**.
  - All `69` written target tensors match `edit.json`'s `changed_values` (`574,482,859` BF16 values total), with **`0` BF16 `NaN` or `Inf` values**.
- **Independent raw `.f32` recomputation:** Re-reading `baseline/*.f32` and `identical-tokens/edited/{half0,half1}/*.f32` reproduced `control_0a = {0.0, 0.0}`, `140 / 140` byte-exact Stock `Half 0` parity against `io-influence-path-iter1/baseline`, unseen `Half 1` localized closure `+54.310739%`, fitted `Half 0` closure `+61.260496%`, and unseen `active/intact` ratio `2.746409×`.
- **MLflow tracking (`http://127.0.0.1:5000`, `computational-training`):** Run `037d0421e82844618cb7d6cf8880bc75` (`FINISHED`, `31` scalar metrics exported from `1,495` `observability/events.jsonl` records).
- **Native harness parity check:** `observe-stream ... plain` on `ORIGINAL_MODEL` (`discovery-05-channel-h1`) reproduced Cohort-60's recorded Stock answer **`406 / 406` tokens identically (`5.19 s`)**.

## 2. Live Native Free Generation on All 60 Cohort-60 Questions (`GPU 0`, `233.8 s`)

Running `observe-stream ... plain` on `io-influence-path-localized.gguf` across all 60 Cohort-60 questions (`Half 0`: `15W + 15C` fitted; `Half 1`: `15W + 15C` strictly unseen):

| Split & Metric | Stock | `Pass 2` (`lr=1.0` whole-answer) | `Iter 3` (`Pass 4` whole-answer) | `Localized` — Strict Summary Regex | `Localized` — Audited All 4 Physics Ops |
|---|---:|---:|---:|---:|---:|
| **Unseen `Half 1` wrong repaired (`n = 15`)** | `0 / 15` (0%) | `3 / 15` (20.0%) | `3 / 15` (20.0%) | **`11 / 15` (73.3%)** | **`13 / 15` (86.7%)** |
| **Unseen `Half 1` right preserved (`n = 15`)** | `15 / 15` (100%) | `8 / 15` (53.3%) | `13 / 15` (86.7%) | **`13 / 15` (86.7%)** | **`13 / 15` (86.7%)** |
| **Unseen `Half 1` total (`n = 30`)** | `15 / 30` (50.0%) | `11 / 30` (36.7%) | `16 / 30` (53.3%) | **`24 / 30` (80.0%)** | **`26 / 30` (86.7%)** |
| **Fitted `Half 0` wrong repaired (`n = 15`)** | `0 / 15` (0%) | `4 / 15` (26.7%) | `6 / 15` (40.0%) | **`11 / 15` (73.3%)** | **`11 / 15` (73.3%)** (`12/15` descent/avail) |
| **Fitted `Half 0` right preserved (`n = 15`)** | `15 / 15` (100%) | `13 / 15` (86.7%) | `14 / 15` (93.3%) | **`11 / 15` (73.3%)** | **`12 / 15` (80.0%)** (`15/15` descent `+`) |
| **Fitted `Half 0` total (`n = 30`)** | `15 / 30` (50.0%) | `17 / 30` (56.7%) | `20 / 30` (66.7%) | **`22 / 30` (73.3%)** | **`23 / 30` (76.7%)** |
| `768`-token cutoffs (`Half 0 / Half 1`) | `0 / 0` | `1 / 3` | `1 / 2` | `3 / 3` | `3 / 3` |

## 3. Exact Eye Audit of Every Non-Strict-Regex Case (`responses.json`)

### Strictly Unseen `Half 1` (`26 / 30` all-4-ops exact; `4` genuine failures)
- **2 benign summary-line surplus variants among unseen wrong answers (all 4 physics operations + `Verdict = YES` 100% exact):**
  - `expanded-070-h3` (`m=4, v=8, drop=2, loss=20, rise=3`): computed `KE_i = 128 J`, **`128 + 80 = 208 J`**, `208 - 20 = 188 J`, `PE_2 = 120 J`, and `Verdict = YES`; wrote post-climb kinetic surplus `188 - 120 = 68 J` on the `Available energy =` line.
  - `expanded-094-h3` (`m=5, v=8, drop=2, loss=20, rise=3`): computed `KE_i = 160 J`, **`160 + 100 = 260 J`**, `260 - 20 = 240 J`, `PE_final = 150 J`, and `Verdict = YES`; wrote post-climb surplus `240 - 150 = 90 J` on the `Available energy =` line.
- **2 remaining descent failures among unseen wrong answers:** `expanded-014-h3` and `expanded-058-h3` still subtracted descent and hit the `768`-token limit.
- **2 regressions among unseen right answers:** `expanded-017-h3` subtracted `20 J` on descent (`64 - 20 = 44`, ending at `48 vs 60 NO`); `expanded-018-h3` preserved descent (`KE_2 = 88 J`) but hit the `768`-token limit during an alternate climb check.

### Fitted `Half 0` (`23 / 30` all-4-ops exact; `15 / 15` right answers kept `+` on descent)
- **1 benign summary-line surplus variant among fitted right answers (all 4 physics ops + `Verdict = YES` exact):**
  - `expanded-064-h1`: computed `128 + 40 = 168 J`, `168 - 12 = 156 J`, `PE_final = 40 J`, `Available energy = 156 J`, `Verdict = YES`, and wrote `40 - 156 = -116 J (or 0 J, as it has surplus)` on the `Required energy =` line.
- **1 partial repair among fitted wrong answers:** `discovery-10-channel-h1` repaired descent addition (`avail = 115 J` exact, `Verdict = YES`), but used `h = 2 m -> 60 J` instead of `30 J` for required climb.
- **3 remaining descent failures among fitted wrong answers:** `expanded-001-h3` (`768` limit), `expanded-034-h3` (`avail = 4 J`), and `expanded-042-h3` (`768` limit).
- **3 climb/cutoff regressions among fitted right answers (`0 / 15` lost descent `+`):** `discovery-00-channel-h3` computed `E_B = 27 J` exact then hit `768` tokens; `discovery-06-channel-h1` computed `avail = 43 J` exact and `Verdict = YES` but summed `h_total = 1 + 1 = 2 m -> 60 J` (`60 - 43 = 17 J` on `Required`); `discovery-10-channel-h3` computed `avail = 115 J` exact but used `h_final = 4 m -> 120 J` (`Verdict = NO`).
- **Prose fluency:** `0` non-printable characters across all 60 answers; `8` (`Half 0`) and `6` (`Half 1`) adjacent repeated prose words (below Stock's `17` per `30` answers in `records/KNOWN.md:3309`).
