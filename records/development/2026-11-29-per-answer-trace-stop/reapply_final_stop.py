#!/usr/bin/env python3
"""Reapply the CURRENT stop function to the numeric summaries saved by replay_saved_half0.py.

No traces are read, nothing is relocalized or recaptured: only `edited_summary` and the saved edit counts from
after-fix-<label>.json go into evaluate_wrong_to_correct_trace_stop_signal. Output records the source hash used.
Usage: python3 -I reapply_final_stop.py <after-fix-label.json> <out.json>
"""
import hashlib, json, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / 'code/signal-trace'))
from pipeline.weight_edit import io_influence_experiment as exp
src = ROOT / 'code/signal-trace/pipeline/weight_edit/io_influence_experiment.py'
d = json.loads(Path(sys.argv[1]).read_text())
stock = float(d['stock_summary']['mean_distance_to_correct_answer_trace'])
ed = d['identity']['edit_json']
dec = exp.evaluate_wrong_to_correct_trace_stop_signal(
    step_trace_summary=d['edited_summary'], initial_distance_to_correct_answer_trace=stock,
    best_distance_to_correct_answer_trace=stock, best_observed_distance=stock,
    consecutive_steps_without_getting_closer=0, matrices_written=int(ed['matrices_written']),
    total_changed_values=int(ed['total_changed_values']), weights_changed=True)
out = dict(label=d['identity']['label'], source_used_for_captured_summaries=d['identity']['source']['files'],
           stop_function_source_sha256=hashlib.sha256(src.read_bytes()).hexdigest(), decision=dec)
Path(sys.argv[2]).write_text(json.dumps(out, indent=1) + '\n')
print(json.dumps(dec, indent=1))
