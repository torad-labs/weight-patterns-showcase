// The packaged machine export keeps participating block intervals, not cycle counts.
// Return them to the phase viewer without inventing launches, counters or timings.
export function publicBundle(recording, anatomy) {
  if (recording.schema !== "qgre.mechanical-replay.v1" || anatomy.revision !== recording.sourceRevision) {
    throw new Error("The replay and assembly must come from the same source revision.");
  }

  const timelines = recording.captures.map(capture => {
    const {layers, steps, position, tablesSha} = capture;
    const shared = layers.filter(layer => layer.owner !== layer.id).length;
    return {
      id: capture.id,
      label: recording.label + " · " + position,
      source: {path: capture.source},
      events: [],
      captureTopology: {
        schema: "qgre.capture-topology.v1",
        bindingSha: tablesSha,
        perLayerInput: true,
        modelFacts: {
          layer_is_sliding: layers.map(l => l.kind).join(""),
          num_kv_shared_layers: String(shared),
        },
        windows: layers.map(l => String(l.window)),
      },
      launchBinding: {position, launch_tables_sha256: tablesSha},
      internalReplay: {
        schema: "qgre.phase-replay.v1", clock: "globaltimer", token: position,
        coverage: capture.coverage, semantics: capture.semantics,
        layers: layers.map(l => ({id: String(l.id), kind: l.kind})),
        steps: steps.map(step => ({
          ...step, layer: String(step.layer),
          observations: step.observations.map(([block, start, end, sm]) => ({
            block: String(block), sm, startNs: String(start), endNs: String(end),
            participating: true, cycles: null,
          })),
        })),
      },
    };
  });

  return {
    schema: "qgre.decode-replay.v1", label: recording.label,
    architecture: {revision: anatomy.revision, binding: anatomy.binding},
    models: [{...anatomy, id: "gemma4", label: recording.label, layers: recording.captures[0].layers}],
    timelines, counters: [],
    limitations: ["Participating blocks only. Cycle counts and launch timelines are not in this export."],
  };
}
