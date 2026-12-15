"""Public offline field projection only. No MLflow SDK, network or operator state."""
TRACE_FIELDS = (
    'phase', 'trace_level', 'training_step', 'solver_accepted_iteration',
    'solver_product_index', 'proposal_evaluation_index', 'proposal_evaluation_kind',
    'project', 'folder', 'operation', 'declaration_sha256', 'original_model_sha256',
    'model_sha256', 'reference_sha256', 'target_source_sha256', 'cohort_source_sha256',
    'cohort_tokens_source_sha256', 'baseline_index_sha256', 'synthetic_fixture', 'organization',
    'member', 'role', 'grid_x', 'grid_y', 'training_member',
    'model_revision', 'generation', 'historical_update', 'model_identity',
    'source_model_generation', 'model_generation', 'target_model_generation',
    'source_observation_record', 'source_observation_sha256',
    'model_identity_kind', 'model_identity_run', 'response_kind',
    'matrix', 'operation_call_index',
)
OPERATION_DETAILS = frozenset(('model.layer', 'model.keys', 'model.parameter',
    'model.normalize', 'model.activation', 'model.rotary', 'model.projection',
    'model.shared_projection', 'model.embedding_rows', 'model.attention',
    'model.feed_forward', 'model.per_layer_merge', 'weights.encode',
    'weights.install_chunk', 'proposal.round_native'))


def tag_value(value):
    return str(value).lower() if isinstance(value, bool) else str(value)


def trace_tags(start, end):
    """Promote explicit recorded context into MLflow's searchable trace tags."""
    supplied = start['attributes'] | end['attributes']
    tags = {f'wp_{key}': tag_value(supplied[key]) for key in TRACE_FIELDS if key in supplied}
    tags.update(wp_local_trace_id=start['trace_id'], wp_source='recorded_events')
    # Preserve the recorded trace_level verbatim. Presentation is a separate,
    # explicit observer classification; worker roots never acquire invented
    # parent/step/revision context from this grouping rule.
    tags['wp_view'] = ('operation_detail' if start['name'] in OPERATION_DETAILS else
                       'product_detail' if supplied.get('trace_level') == 'detail' else 'phase')
    if start['name'] in OPERATION_DETAILS and not start.get('parent_id') and not start.get('parent_trace_id'):
        tags['wp_context_coverage'] = 'source_operator_root_without_parent'
    if start.get('parent_trace_id') is not None:
        tags['wp_parent_trace_id'] = start['parent_trace_id']
        parent = start.get('parent_id') or supplied.get('parent_span_id')
        if parent is not None:
            tags['wp_parent_span_id'] = tag_value(parent)
    return tags
