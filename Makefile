# Weight Patterns Showcase — Standalone CPU Verification & Paper Build Makefile
#
# Repository: https://github.com/torad-labs/weight-patterns-showcase
#
# All test and verification targets run strictly on CPU (CUDA_VISIBLE_DEVICES="")
# with bounded thread counts and require no GPU, GGUF weights, or network access.

SHELL := /bin/bash
PYTHON ?= python3
GUARD := code/signal-trace/pipeline/research_guard
OFFLINE := $(CPU_ENV) $(PYTHON) -I -B $(GUARD)/offline_checks.py
.DEFAULT_GOAL := help

SHOWCASE_URL := https://github.com/torad-labs/weight-patterns-showcase
CPU_ENV := CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1

CORE_TEST_MODULES := \
	tests.test_final_experiment \
	tests.test_full_state \
	tests.test_full_graph \
	tests.test_full_graph_stream \
	tests.test_full_loss_maps \
	tests.test_native_graph \
	tests.test_native_key_anchor \
	tests.test_trace_response \
	tests.test_model_trace_response \
	tests.test_vector_chance \
	tests.test_turn_pair \
	tests.test_compare_occurrences \
	tests.test_complete_overlap \
	tests.test_common_prefix_training \
	tests.test_group_contrast \
	tests.test_group_contrast_training \
	tests.test_group_disk_state \
	tests.test_trace_diagnostic \
	tests.test_trace_stopping \
	tests.test_validation_stopping \
	tests.test_observability \
	tests.test_recorded_losses \
	tests.test_forbidden_scan \
	tests.test_forbidden_bytes \
	tests.test_parameter_sources \
	tests.test_research_layout \
	tests.test_storage_archives \
	tests.test_round2_verifier.Round2Verifier.test_complete_overlap_declaration_passes \
	tests.test_round2_verifier.Round2Verifier.test_the_runs_folder_itself_is_not_an_input \
	tests.test_round2_verifier.Round2Verifier.test_a_target_or_an_input_that_is_no_path_is_reported_not_raised \
	tests.test_round2_verifier.Round2Verifier.test_missing_reasoning_fields_fail \
	tests.test_round2_verifier.Round2Verifier.test_bare_or_underived_parameter_fails \
	tests.test_round2_verifier.Round2Verifier.test_edit_needs_an_overlap_target \
	tests.test_round2_verifier.Round2Verifier.test_first_attempt_reference_and_unlisted_run_fail \
	tests.test_round2_verifier.Round2Verifier.test_original_model_read_needs_declared_hash \
	tests.test_round2_verifier.Round2Verifier.test_uncommitted_declaration_and_result_are_valid_records \
	tests.test_round2_verifier.Round2Verifier.test_sweep_record_does_not_require_a_separate_step_5_run \
	tests.test_round2_verifier.Round2Verifier.test_native_record_can_be_updated_after_outputs_exist

WEIGHT_EDIT_TEST_MODULES := $(addprefix pipeline.weight_edit.,test_io_influence_path test_io_influence_perf_parity test_harmony_path test_layerwise_harmony test_layerwise_harmony_stars test_trace_simulator test_proportional_ratio test_subspace_signal test_postbank_receiver_hub test_postbank_orthocomp_hub test_postbank_multirank_tower_hub test_postbank_samehistory_tower_hub)
MODULES ?= $(CORE_TEST_MODULES) $(WEIGHT_EDIT_TEST_MODULES)

GUARD_TEST_MODULES := \
	tests.test_round2_verifier.Round2Verifier.test_status_page_exact_run_id \
	pipeline.research_guard.test_evidence_ledger pipeline.research_guard.test_offline_coding \
	pipeline.research_guard.test_purity_guard \
	tests.test_recorded_losses \
	tests.test_forbidden_scan \
	tests.test_forbidden_bytes \
	tests.test_parameter_sources \
	tests.test_research_layout \
	tests.test_storage_archives \
	tests.test_round2_verifier.Round2Verifier.test_complete_overlap_declaration_passes \
	tests.test_round2_verifier.Round2Verifier.test_missing_reasoning_fields_fail \
	tests.test_round2_verifier.Round2Verifier.test_bare_or_underived_parameter_fails \
	tests.test_round2_verifier.Round2Verifier.test_first_attempt_reference_and_unlisted_run_fail

.PHONY: help test-apps verify-release verify verify-all checksums test test-cpu test-guard test-lean score-protocol figures catalog replay-evidence paper

help:
	@echo "Additional checks: make test-apps verify-release"
	@echo 'Offline: make checksums test-guard test-lean replay-evidence score-protocol figures test-cpu verify-all'

checksums:
	@$(OFFLINE) checksums

test: test-cpu

test-cpu:
	@$(OFFLINE) tests $(MODULES)

test-guard:
	@$(CPU_ENV) $(PYTHON) -I -B $(GUARD)/purity_guard.py --strict
	@$(OFFLINE) tests $(GUARD_TEST_MODULES)

test-lean:
	@PATH="$$HOME/.elan/bin:$$PATH" $(CPU_ENV) PYTHONPATH=code/signal-trace $(PYTHON) -B $(GUARD)/lean_spec.py
	@PATH="$$HOME/.elan/bin:$$PATH" $(CPU_ENV) PYTHONPATH=code/signal-trace $(PYTHON) -B $(GUARD)/capability_relationships_spec.py
	@PATH="$$HOME/.elan/bin:$$PATH" $(CPU_ENV) PYTHONPATH=code/signal-trace $(PYTHON) -B $(GUARD)/all_lean_specs.py
	@REQUIRE_LEAN=1 $(OFFLINE) tests pipeline.research_guard.test_lean_spec tests.test_lean_spec

figures:
	@$(OFFLINE) figures

catalog:
	@$(OFFLINE) catalog

replay-evidence: catalog
	@$(OFFLINE) ledger

score-protocol: ## Verify prospective operation-forecast scorer (pass FORECAST=... OUTCOMES=... SHA256=... or run built-in check)
	@if [ -n "$(FORECAST)" ] && [ -n "$(OUTCOMES)" ] && [ -n "$(SHA256)" ]; then \
		$(CPU_ENV) $(PYTHON) -B reports/descent-trace-repair/score_forecasts.py "$(FORECAST)" "$(OUTCOMES)" --forecast-sha256 "$(SHA256)"; \
	elif [ -n "$(FORECAST)$(OUTCOMES)$(SHA256)" ]; then echo "All three inputs required" >&2; exit 2; \
	else echo "[SYNTHETIC-FIXTURE] No empirical result"; \
		tmp="$$(mktemp -d "$${TMPDIR:-/tmp}/wp-protocol-check.XXXXXX")" && \
		trap 'rm -rf "$$tmp"' EXIT && \
		printf '%s\n' '{"study":"protocol-smoke","source_model":"gemma4-e2b-bf16","edit":"declared-edit-0","operations":[{"case":"held-A","operation":"descent-1","family":"family-A","before":"wrong","prediction":"repair","evidence":"pre-edit 105-merge turn alignment"},{"case":"held-A","operation":"friction-1","family":"family-A","before":"right","prediction":"preserve","evidence":"shared orthogonal subspace"}]}' > "$$tmp/forecast.json" && \
		printf '%s\n' '{"study":"protocol-smoke","source_model":"gemma4-e2b-bf16","edit":"declared-edit-0","operations":[{"case":"held-A","operation":"descent-1","after":"right"},{"case":"held-A","operation":"friction-1","after":"right"}]}' > "$$tmp/outcomes.json" && \
		digest="$$(sha256sum "$$tmp/forecast.json" | awk '{print $$1}')" && \
		$(CPU_ENV) $(PYTHON) -B reports/descent-trace-repair/score_forecasts.py "$$tmp/forecast.json" "$$tmp/outcomes.json" --forecast-sha256 "$$digest"; \
	fi


paper:
	@cd reports/descent-trace-repair && $(CPU_ENV) $(PYTHON) -B render.py

verify: checksums test-guard score-protocol replay-evidence figures test-cpu
verify-all: verify test-lean

test-apps:
	@set -e; for dir in faraday-observatory influence-observatory run-monitor trace-path-card shared; do \
		$(CPU_ENV) $(PYTHON) -B -m unittest discover -s "apps/$$dir"; done
	@node --test apps/decode-replay/*.test.js
	@bun run --cwd apps/decode-machine test

verify-release: verify-all test-apps
	@$(CPU_ENV) $(PYTHON) -I -B $(GUARD)/release_bindings.py
	@$(OFFLINE) checksums
