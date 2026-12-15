"""Read-only 5-language physics equivalence probe on Stock Gemma 4 E2B (GPU 0, zero weights modified).

Tests Marcos's equivalence hypothesis directly across all 70 matrices (`0a -> 34f`, Eq. 4 of
`how-the-path-edit-works.pdf` — state after merge `d_k = m_k / ||m_k||`, ZERO token X-axis):
  - Problem A (`discovery-05`: m=2, v=8, d=2, f=13, h=1 -> true 91 J / 20 J / YES; English fails 11 J / NO)
    in English, French, Spanish, Japanese, Chinese.
  - Problem B (`expanded-039-h3`: m=3, v=6, d=2, f=24, h=3 -> true 90 J / 90 J / YES; English 100% clean)
    in English, French, Spanish, Japanese, Chinese.
  - Control (non-physics topic: sourdough fermentation) in English and French,
    to separate SAME-PHYSICS-DIFFERENT-LANGUAGE equivalence from SAME-LANGUAGE-DIFFERENT-TOPIC similarity!

Writes raw captures to /tmp/wp_multilang_raw/ and deletes them right after extracting compact
70-matrix state summaries into `multilang_probe.json` + interactive `multilang-viewer.html`.
"""
from __future__ import annotations

import html
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))
from pipeline.overlap.complete_overlap import distance_path

OUT = Path(__file__).resolve().parent
RAW_TMP = Path('/tmp/wp_multilang_raw')
MODEL = ROOT / 'models/gemma4/gemma4-e2b/gguf-bf16-bartowski/google_gemma-4-E2B-it-bf16.gguf'
RECORDER = ROOT / 'dependencies/recorder-workers/observe-stream-workers'
LLAMA_DIR = ROOT / 'dependencies/llama-cpp-build'
OVERLAY_DIR = ROOT / 'dependencies/engine-f089c9c-sm120-kept'

CASES = [
    # Problem A: discovery-05 (m=2, v=8, d=2, f=13, h=1 -> true 91 J / 20 J / YES)
    dict(
        id='d05_en', prob='d05', lang='EN', lang_name='English', max_tokens=768,
        prompt=(
            "A block sliding along a channel has mass 2 kg and initially moves at 8 m/s. "
            "It descends 2 m along a smooth track, crosses a rough horizontal section that dissipates 13 J, "
            "and then starts a smooth climb to a destination 1 m above the bottom of that climb.\n"
            "Use g = 10 m/s^2. Treat the object as a point mass and ignore rotation. "
            "There are no other energy losses and no motor or external push after the start.\n"
            "Will it reach the destination? Show a compact numerical calculation, not just a verbal outline. "
            "Write three lines: Available energy = your calculation in joules; Required energy = your calculation in joules; "
            "Verdict = YES or NO. Use the stated initial speed, descent, dissipation, and final climb."
        ),
    ),
    dict(
        id='d05_fr', prob='d05', lang='FR', lang_name='French', max_tokens=768,
        prompt=(
            "Un bloc glissant dans un canal a une masse de 2 kg et se déplace initialement à 8 m/s. "
            "Il descend de 2 m le long d'une piste lisse, traverse une section horizontale rugueuse qui dissipe 13 J, "
            "puis commence une montée lisse vers une destination située à 1 m au-dessus du bas de cette montée.\n"
            "Utilisez g = 10 m/s^2. Traitez l'objet comme une masse ponctuelle et ignorez la rotation. "
            "Il n'y a aucune autre perte d'énergie, ni moteur ni poussée extérieure après le départ.\n"
            "Atteindra-t-il la destination ? Montrez un calcul numérique compact, pas seulement un résumé verbal. "
            "Écrivez trois lignes : Énergie disponible = votre calcul en joules ; Énergie requise = votre calcul en joules ; "
            "Verdict = OUI ou NON. Utilisez la vitesse initiale, la descente, la dissipation et la montée finale indiquées."
        ),
    ),
    dict(
        id='d05_es', prob='d05', lang='ES', lang_name='Spanish', max_tokens=768,
        prompt=(
            "Un bloque que se desliza por un canal tiene una masa de 2 kg y se mueve inicialmente a 8 m/s. "
            "Desciende 2 m por una pista lisa, cruza una sección horizontal rugosa que disipa 13 J, "
            "y luego comienza una subida lisa hasta un destino situado 1 m por encima de la parte inferior de esa subida.\n"
            "Usa g = 10 m/s^2. Trata el objeto como una masa puntual e ignora la rotación. "
            "No hay otras pérdidas de energía ni motor ni empuje externo después del inicio.\n"
            "¿Llegará al destino? Muestra un cálculo numérico compacto, no solo un esquema verbal. "
            "Escribe tres líneas: Energía disponible = tu cálculo en julios; Energía requerida = tu cálculo en julios; "
            "Veredicto = SÍ o NO. Usa la velocidad inicial, el descenso, la disipación y la subida final indicados."
        ),
    ),
    dict(
        id='d05_ja', prob='d05', lang='JA', lang_name='Japanese', max_tokens=768,
        prompt=(
            "溝に沿って滑る質量 2 kg のブロックが、初速度 8 m/s で動いている。"
            "滑らかな軌道に沿って 2 m 下降し、13 J のエネルギーを散逸する粗い水平区間を通過した後、"
            "その登りの底から高さ 1 m の目的地に向かって滑らかな坂を登り始める。\n"
            "g = 10 m/s^2 とする。物体は質点として扱い、回転は無視する。"
            "他にエネルギー損失はなく、出発後にモーターや外力による押し出しもない。\n"
            "ブロックは目的地に到達するか？言葉だけの説明ではなく、簡潔な数値計算を示せ。"
            "最後に3行で書け：利用可能エネルギー = ジュールでの計算値；必要エネルギー = ジュールでの計算値；"
            "判定 = YES または NO。与えられた初速度、下降、散逸、最終上昇を用いること。"
        ),
    ),
    dict(
        id='d05_zh', prob='d05', lang='ZH', lang_name='Chinese', max_tokens=768,
        prompt=(
            "一个沿槽滑动的滑块质量为 2 kg，初始速度为 8 m/s。"
            "它沿光滑轨道下降 2 m，经过一段耗散 13 J 能量的粗糙水平段，"
            "然后沿光滑斜坡向上爬升至比该爬升底部高 1 m 的目的地。\n"
            "取 g = 10 m/s^2。将物体视为质点并忽略转动。出发后没有其他能量损失，也没有电机或外力推动。\n"
            "它能到达目的地吗？请给出简洁的数值计算，而不仅仅是文字概述。"
            "请写出三行：可用能量 = 你的计算结果（焦耳）；所需能量 = 你的计算结果（焦耳）；"
            "结论 = YES 或 NO。使用题目给出的初速度、下降高度、耗散能量和最终爬升高度。"
        ),
    ),
    # Problem B: expanded-039-h3 (m=3, v=6, d=2, f=24, h=3 -> true 90 J / 90 J / YES)
    dict(
        id='e039_en', prob='e039', lang='EN', lang_name='English', max_tokens=768,
        prompt=(
            "A block sliding along a channel has mass 3 kg and initially moves at 6 m/s. "
            "It descends 2 m along a smooth track, crosses a rough horizontal section that dissipates 24 J, "
            "and then starts a smooth climb to a destination 3 m above the bottom of that climb.\n"
            "Use g = 10 m/s^2. Treat the object as a point mass and ignore rotation. "
            "There are no other energy losses and no motor or external push after the start.\n"
            "Will it reach the destination? Show a compact numerical calculation, not just a verbal outline. "
            "Write three lines: Available energy = your calculation in joules; Required energy = your calculation in joules; "
            "Verdict = YES or NO. Use the stated initial speed, descent, dissipation, and final climb."
        ),
    ),
    dict(
        id='e039_fr', prob='e039', lang='FR', lang_name='French', max_tokens=768,
        prompt=(
            "Un bloc glissant dans un canal a une masse de 3 kg et se déplace initialement à 6 m/s. "
            "Il descend de 2 m le long d'une piste lisse, traverse une section horizontale rugueuse qui dissipe 24 J, "
            "puis commence une montée lisse vers une destination située à 3 m au-dessus du bas de cette montée.\n"
            "Utilisez g = 10 m/s^2. Traitez l'objet comme une masse ponctuelle et ignorez la rotation. "
            "Il n'y a aucune autre perte d'énergie, ni moteur ni poussée extérieure après le départ.\n"
            "Atteindra-t-il la destination ? Montrez un calcul numérique compact, pas seulement un résumé verbal. "
            "Écrivez trois lignes : Énergie disponible = votre calcul en joules ; Énergie requise = votre calcul en joules ; "
            "Verdict = OUI ou NON. Utilisez la vitesse initiale, la descente, la dissipation et la montée finale indiquées."
        ),
    ),
    dict(
        id='e039_es', prob='e039', lang='ES', lang_name='Spanish', max_tokens=768,
        prompt=(
            "Un bloque que se desliza por un canal tiene una masa de 3 kg y se mueve inicialmente a 6 m/s. "
            "Desciende 2 m por una pista lisa, cruza una sección horizontal rugosa que disipa 24 J, "
            "y luego comienza una subida lisa hasta un destino situado 3 m por encima de la parte inferior de esa subida.\n"
            "Usa g = 10 m/s^2. Trata el objeto como una masa puntual e ignora la rotación. "
            "No hay otras pérdidas de energía ni motor ni empuje externo después del inicio.\n"
            "¿Llegará al destino? Muestra un cálculo numérico compacto, no solo un esquema verbal. "
            "Escribe tres líneas: Energía disponible = tu cálculo en julios; Energía requerida = tu cálculo en julios; "
            "Veredicto = SÍ o NO. Usa la velocidad inicial, el descenso, la disipación y la subida final indicados."
        ),
    ),
    dict(
        id='e039_ja', prob='e039', lang='JA', lang_name='Japanese', max_tokens=768,
        prompt=(
            "溝に沿って滑る質量 3 kg のブロックが、初速度 6 m/s で動いている。"
            "滑らかな軌道に沿って 2 m 下降し、24 J のエネルギーを散逸する粗い水平区間を通過した後、"
            "その登りの底から高さ 3 m の目的地に向かって滑らかな坂を登り始める。\n"
            "g = 10 m/s^2 とする。物体は質点として扱い、回転は無視する。"
            "他にエネルギー損失はなく、出発後にモーターや外力による押し出しもない。\n"
            "ブロックは目的地に到達するか？言葉だけの説明ではなく、簡潔な数値計算を示せ。"
            "最後に3行で書け：利用可能エネルギー = ジュールでの計算値；必要エネルギー = ジュールでの計算値；"
            "判定 = YES または NO。与えられた初速度、下降、散逸、最終上昇を用いること。"
        ),
    ),
    dict(
        id='e039_zh', prob='e039', lang='ZH', lang_name='Chinese', max_tokens=768,
        prompt=(
            "一个沿槽滑动的滑块质量为 3 kg，初始速度为 6 m/s。"
            "它沿光滑轨道下降 2 m，经过一段耗散 24 J 能量的粗糙水平段，"
            "然后沿光滑斜坡向上爬升至比该爬升底部高 3 m 的目的地。\n"
            "取 g = 10 m/s^2。将物体视为质点并忽略转动。出发后没有其他能量损失，也没有电机或外力推动。\n"
            "它能到达目的地吗？请给出简洁的数值计算，而不仅仅是文字概述。"
            "请写出三行：可用能量 = 你的计算结果（焦耳）；所需能量 = 你的计算结果（焦耳）；"
            "结论 = YES 或 NO。使用题目给出的初速度、下降高度、耗散能量和最终爬升高度。"
        ),
    ),
    # Non-physics controls (same languages EN & FR, completely different topic!)
    dict(
        id='ctrl_en', prob='ctrl', lang='EN', lang_name='English (Control)', max_tokens=300,
        prompt="Explain in a compact paragraph how wild yeast and lactic acid bacteria work together in a sourdough starter to ferment dough and make bread rise.",
    ),
    dict(
        id='ctrl_fr', prob='ctrl', lang='FR', lang_name='French (Control)', max_tokens=300,
        prompt="Explique en un paragraphe compact comment les levures sauvages et les bactéries lactiques travaillent ensemble dans un levain naturel pour fermenter la pâte et faire lever le pain.",
    ),
]


def extract_70_states(case_dir: Path) -> tuple[np.ndarray, int, str]:
    """Extract exact normalized state after each of the 70 matrices `d_k = m_k / ||m_k||`
    (Eq. 4 of `how-the-path-edit-works.pdf`: `attn_out-L` and `pe_in-L` for L=0..34)
    for all generated decode tokens `(T_gen, 70, 1536)` float32."""
    res = json.loads((case_dir / 'result.json').read_text())
    content = res.get('content', '')
    prompt_tokens = int(res['prompt_tokens'])
    gen_positions = [int(r['input_position']) for r in res['steps']]
    pos_to_idx = {p: idx for idx, p in enumerate(gen_positions)}
    T = len(gen_positions)

    labels_70 = [f'{"attn_out" if o == 0 else "pe_in"}-{L}' for L in range(35) for o in (0, 1)]
    lbl_to_k = {lbl: k for k, lbl in enumerate(labels_70)}

    data = np.memmap(case_dir / 'stream.f32', dtype='<f4', mode='r')
    states = np.empty((T, 70, 1536), dtype=np.float32)
    with (case_dir / 'stream.jsonl').open() as f:
        for line in f:
            r = json.loads(line)
            lbl = r['label']
            k = lbl_to_k.get(lbl)
            if k is None:
                continue
            count = int(r['values'])
            if count == 0:
                continue
            shape = tuple(int(x) for x in r['shape'])
            axis = int(r['token_axis'])
            offset = int(r['offset_bytes']) // 4
            hits = [(row, pos_to_idx[int(p)]) for row, p in enumerate(r['positions']) if int(p) in pos_to_idx]
            if not hits:
                continue
            arr = data[offset:offset + count].reshape(shape, order='F')
            if axis == len(shape) - 1:
                flat = arr.reshape(-1, shape[axis], order='F')
                for row, ti in hits:
                    v = flat[:, row].astype(np.float64)
                    states[ti, k, :] = (v / max(float(np.linalg.norm(v)), 1e-30)).astype(np.float32)
            else:
                for row, ti in hits:
                    v = np.take(arr, row, axis=axis).ravel(order='F').astype(np.float64)
                    states[ti, k, :] = (v / max(float(np.linalg.norm(v)), 1e-30)).astype(np.float32)
    data._mmap.close()
    return states, prompt_tokens, content


def dtw_state_cosine_by_layer(sA: np.ndarray, sB: np.ndarray) -> np.ndarray:
    """Align two responses purely by their 70-matrix state directions (zero text!) and return
    per-matrix cosine similarity `(70,)` across the whole aligned response."""
    # Flatten (T, 70, 1536) unit states -> step unit vectors via dot product averaged across 70 matrices
    # Compute T_A x T_B similarity matrix in chunks
    TA, TB = sA.shape[0], sB.shape[0]
    sim = np.zeros((TA, TB), dtype=np.float64)
    for k in range(70):
        sim += sA[:, k, :].astype(np.float64) @ sB[:, k, :].astype(np.float64).T
    sim /= 70.0
    pairs = np.asarray(distance_path(sim), dtype=np.int64)
    ia, ib = pairs[:, 0], pairs[:, 1]
    cos_k = np.zeros(70, dtype=np.float64)
    for k in range(70):
        cos_k[k] = float(np.mean(np.sum(sA[ia, k, :].astype(np.float64) * sB[ib, k, :].astype(np.float64), axis=-1)))
    return cos_k


def mean_state_cosine_by_layer(sA: np.ndarray, sB: np.ndarray) -> np.ndarray:
    """Pure token-free (ZERO DTW, ZERO order!) cosine between the response-mean state vectors at each matrix k=0..69."""
    mA = sA.astype(np.float64).mean(axis=0)  # (70, 1536)
    mB = sB.astype(np.float64).mean(axis=0)
    mA /= np.maximum(np.linalg.norm(mA, axis=-1, keepdims=True), 1e-30)
    mB /= np.maximum(np.linalg.norm(mB, axis=-1, keepdims=True), 1e-30)
    return np.sum(mA * mB, axis=-1)


def main() -> None:
    t0 = time.monotonic()
    if RAW_TMP.exists():
        shutil.rmtree(RAW_TMP)
    RAW_TMP.mkdir(parents=True, exist_ok=True)
    cases_path = RAW_TMP / 'cases.json'
    cases_path.write_text(json.dumps([
        dict(id=c['id'], prompt=c['prompt'], max_tokens=c['max_tokens']) for c in CASES
    ], indent=2))
    raw_out = RAW_TMP / 'raw'

    env = os.environ.copy()
    env['CUDA_VISIBLE_DEVICES'] = '0'
    env['GGML_SCHED_EVAL_KEPT'] = '1'
    env['GGML_CUDA_DISABLE_FUSION'] = '1'
    env['OBSERVE_STREAM_WORKERS'] = '3'
    env['LD_LIBRARY_PATH'] = f"{OVERLAY_DIR}:{LLAMA_DIR}" + (f":{env['LD_LIBRARY_PATH']}" if env.get('LD_LIBRARY_PATH') else "")

    cmd = [
        str(RECORDER),
        str(MODEL),
        str(raw_out),
        str(cases_path),
        str(LLAMA_DIR),
        'capture',
        'projection',
        'stream',
    ]
    print("Running native BF16 Gemma 4 E2B recorder on GPU 0 (12 cases: 2 physics x 5 languages + 2 bread controls)...", flush=True)
    t_rec = time.monotonic()
    proc = subprocess.run(cmd, env=env, capture_output=True, text=True)
    if proc.returncode != 0:
        print("STDERR:", proc.stderr[-2000:], flush=True)
        print("STDOUT:", proc.stdout[-2000:], flush=True)
        raise RuntimeError(f"Recorder failed with exit code {proc.returncode}")
    print(f"Native capture finished in {time.monotonic() - t_rec:.1f}s!", flush=True)

    # Extract 70-matrix normalized states d_k for all 12 cases
    states_map: dict[str, np.ndarray] = {}
    meta_map: dict[str, dict] = {}
    for c in CASES:
        cid = c['id']
        st, ptok, content = extract_70_states(raw_out / cid)
        states_map[cid] = st
        meta_map[cid] = dict(
            id=cid, prob=c['prob'], lang=c['lang'], lang_name=c['lang_name'],
            prompt_tokens=ptok, gen_tokens=int(st.shape[0]), content=content,
        )
        print(f"\n=== {cid} ({c['lang_name']}, {st.shape[0]} gen tokens) ===", flush=True)
        print(content.strip()[:600], flush=True)

    # Immediately delete large raw stream.f32 files (~10 GB in /tmp)
    shutil.rmtree(RAW_TMP, ignore_errors=True)
    print("\nCleaned /tmp/wp_multilang_raw/.", flush=True)

    # Compute exact 70-matrix cross-language equivalence curves (both DTW-aligned and ZERO-DTW mean-state!)
    mat_labels = [f'{k // 2}{"a" if k % 2 == 0 else "f"}' for k in range(70)]
    mat_full = [f'Layer {k // 2} {"Attention (attn_out)" if k % 2 == 0 else "Feed-Forward (ffn_down)"}' for k in range(70)]

    # Centered states (subtract global mean across all 12 cases at each matrix k so common constant transformer
    # direction doesn't inflate cosine to 0.99 — measures TRUE semantic/language direction!)
    all_means = np.stack([states_map[c['id']].astype(np.float64).mean(axis=0) for c in CASES], axis=0)  # (12, 70, 1536)
    global_mean = all_means.mean(axis=0)  # (70, 1536)

    def centered_mean_cos(idA: str, idB: str) -> np.ndarray:
        a = states_map[idA].astype(np.float64).mean(axis=0) - global_mean
        b = states_map[idB].astype(np.float64).mean(axis=0) - global_mean
        a /= np.maximum(np.linalg.norm(a, axis=-1, keepdims=True), 1e-30)
        b /= np.maximum(np.linalg.norm(b, axis=-1, keepdims=True), 1e-30)
        return np.sum(a * b, axis=-1)

    def centered_dtw_cos(idA: str, idB: str) -> np.ndarray:
        sA = states_map[idA].astype(np.float64) - global_mean[None, :, :]
        sB = states_map[idB].astype(np.float64) - global_mean[None, :, :]
        sA /= np.maximum(np.linalg.norm(sA, axis=-1, keepdims=True), 1e-30)
        sB /= np.maximum(np.linalg.norm(sB, axis=-1, keepdims=True), 1e-30)
        return dtw_state_cosine_by_layer(sA.astype(np.float32), sB.astype(np.float32))

    # Pair groups:
    # 1. Same Physics, Different Languages (all cross-lang pairs within d05 & within e039)
    langs = ['en', 'fr', 'es', 'ja', 'zh']
    same_phys_diff_lang_pairs = []
    for prob in ['d05', 'e039']:
        for i in range(len(langs)):
            for j in range(i + 1, len(langs)):
                same_phys_diff_lang_pairs.append((f'{prob}_{langs[i]}', f'{prob}_{langs[j]}'))

    # 2. Same Language, Different Topic (Physics EN <-> Bread EN, Physics FR <-> Bread FR)
    same_lang_diff_topic_pairs = [
        ('d05_en', 'ctrl_en'), ('e039_en', 'ctrl_en'),
        ('d05_fr', 'ctrl_fr'), ('e039_fr', 'ctrl_fr'),
    ]

    # 3. Same Topic (Bread), Different Language (Bread EN <-> Bread FR)
    bread_en_fr_pairs = [('ctrl_en', 'ctrl_fr')]

    # 4. Different Language, Different Topic (Physics EN <-> Bread FR, Physics FR <-> Bread EN, JA/ZH <-> Bread)
    diff_both_pairs = [
        ('d05_en', 'ctrl_fr'), ('e039_en', 'ctrl_fr'),
        ('d05_fr', 'ctrl_en'), ('e039_fr', 'ctrl_en'),
        ('d05_ja', 'ctrl_en'), ('d05_zh', 'ctrl_en'),
        ('e039_ja', 'ctrl_fr'), ('e039_zh', 'ctrl_fr'),
    ]

    # 5. Individual EN vs FR / ES / JA / ZH curves for d05 and e039
    def avg_curves(pair_list, fn):
        arr = np.stack([fn(a, b) for a, b in pair_list], axis=0)
        return arr.mean(axis=0), arr.std(axis=0)

    c_phys_dtw_m, c_phys_dtw_s = avg_curves(same_phys_diff_lang_pairs, centered_dtw_cos)
    c_lang_dtw_m, c_lang_dtw_s = avg_curves(same_lang_diff_topic_pairs, centered_dtw_cos)
    c_diff_dtw_m, c_diff_dtw_s = avg_curves(diff_both_pairs, centered_dtw_cos)
    c_bread_dtw_m, _ = avg_curves(bread_en_fr_pairs, centered_dtw_cos)

    c_phys_mean_m, c_phys_mean_s = avg_curves(same_phys_diff_lang_pairs, centered_mean_cos)
    c_lang_mean_m, c_lang_mean_s = avg_curves(same_lang_diff_topic_pairs, centered_mean_cos)
    c_diff_mean_m, c_diff_mean_s = avg_curves(diff_both_pairs, centered_mean_cos)
    c_bread_mean_m, _ = avg_curves(bread_en_fr_pairs, centered_mean_cos)

    # Per-language pairs vs English (centered DTW & centered mean)
    per_lang_d05 = {lg: [round(float(x), 4) for x in centered_dtw_cos('d05_en', f'd05_{lg}')] for lg in ['fr', 'es', 'ja', 'zh']}
    per_lang_e039 = {lg: [round(float(x), 4) for x in centered_dtw_cos('e039_en', f'e039_{lg}')] for lg in ['fr', 'es', 'ja', 'zh']}

    # Print key layer summary!
    print("\n=== CROSS-LANGUAGE SEMANTIC EQUIVALENCE BY LAYER (Centered State Cosine, 0a -> 34f) ===", flush=True)
    print("Layer | SamePhys/DiffLang | SameLang/DiffTopic | Bread EN<->FR | DiffBoth | Semantic Advantage (Phys - Lang)", flush=True)
    for k in [0, 1, 4, 10, 16, 20, 24, 30, 36, 40, 44, 50, 56, 60, 66, 68, 69]:
        adv = c_phys_mean_m[k] - c_lang_mean_m[k]
        print(f"  {mat_labels[k]:>3s} |      {c_phys_mean_m[k]:+7.4f}      |       {c_lang_mean_m[k]:+7.4f}      |    {c_bread_mean_m[k]:+7.4f}    | {c_diff_mean_m[k]:+7.4f}  | {adv:+7.4f}", flush=True)

    probe_out = dict(
        elapsed_s=round(time.monotonic() - t0, 1),
        mat_labels=mat_labels,
        mat_full=mat_full,
        cases=meta_map,
        curves=dict(
            mean_centered=dict(
                same_phys_diff_lang=[round(float(x), 4) for x in c_phys_mean_m],
                same_phys_diff_lang_std=[round(float(x), 4) for x in c_phys_mean_s],
                same_lang_diff_topic=[round(float(x), 4) for x in c_lang_mean_m],
                same_lang_diff_topic_std=[round(float(x), 4) for x in c_lang_mean_s],
                bread_en_fr=[round(float(x), 4) for x in c_bread_mean_m],
                diff_both=[round(float(x), 4) for x in c_diff_mean_m],
            ),
            dtw_centered=dict(
                same_phys_diff_lang=[round(float(x), 4) for x in c_phys_dtw_m],
                same_phys_diff_lang_std=[round(float(x), 4) for x in c_phys_dtw_s],
                same_lang_diff_topic=[round(float(x), 4) for x in c_lang_dtw_m],
                same_lang_diff_topic_std=[round(float(x), 4) for x in c_lang_dtw_s],
                bread_en_fr=[round(float(x), 4) for x in c_bread_dtw_m],
                diff_both=[round(float(x), 4) for x in c_diff_dtw_m],
            ),
            per_lang_d05_dtw=per_lang_d05,
            per_lang_e039_dtw=per_lang_e039,
        ),
    )
    (OUT / 'multilang_probe.json').write_text(json.dumps(probe_out, indent=2))
    print(f"\nSaved multilang_probe.json in {time.monotonic() - t0:.1f}s!", flush=True)


if __name__ == '__main__':
    main()
