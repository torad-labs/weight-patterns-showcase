import {assertFields} from "./assert-fields.mjs";
import {test} from "node:test";
import assert from "node:assert/strict";
import { normalizeInternalReplay, normalizeInternalCapture, layerGraph, stepMetrics, rankedSteps } from "./internal-model.mjs";

const raw=()=>({
  schema:"qgre.phase-replay.v1", clock:"globaltimer", token:"1067",
  layers:[{id:"0",kind:"S"},{id:"1",kind:"F"}],
  steps:[
    {id:"l0:work",layer:"0",name:"Output projection",kind:"work",fromTap:"A",toTap:"B",parent:null,predecessors:[],description:"Project attention output",observations:[
      {block:"0",sm:"4",startNs:"100",endNs:"180",cycles:"200",participating:true},
      {block:"1",sm:"7",startNs:"110",endNs:"200",cycles:"230",participating:true}]},
    {id:"l0:wait",layer:"0",name:"Wait for output",kind:"wait",fromTap:"B",toTap:"C",parent:null,predecessors:["l0:work"],description:"Consume the published output",observations:[
      {block:"0",sm:"4",startNs:"180",endNs:"220",cycles:"100",participating:true},
      {block:"1",sm:"7",startNs:"200",endNs:"225",cycles:"60",participating:true}]},
    {id:"l0:inner",layer:"0",name:"Weight stream",kind:"work",fromTap:"W0",toTap:"W1",parent:"l0:work",predecessors:[],description:"Read weights and perform the matvec",observations:[
      {block:"0",sm:"4",startNs:"120",endNs:"160",cycles:"100",participating:true}]}
  ]
});
test("a layer is a connected graph of timed work and waits, with drill-down children",()=>{
  const r=normalizeInternalReplay(raw()),g=layerGraph(r,"0");
  assert.deepEqual(g.nodes.map(n=>n.id), ["l0:work","l0:wait"]);
  assert.deepEqual(g.edges, [{from:"l0:work",to:"l0:wait"}]);
  assert.deepEqual(layerGraph(r,"0","l0:work").nodes.map(n=>n.id), ["l0:inner"]);
  assert.equal(g.nodes[0].name, "Output projection");
});
test("step metrics retain critical span, block duration, skew and wait tail as different quantities",()=>{
  const r=normalizeInternalReplay(raw()),work=stepMetrics(r.steps[0]),wait=stepMetrics(r.steps[1]);
  assertFields(work, {start:100,end:200,critical:90,envelope:100,minBlock:80,maxBlock:90,blocks:2});
  assertFields(wait, {start:180,end:225,critical:25,envelope:45,maxBlock:40,arrivalSkew:20});
  assertFields(wait.observations[0], {beforeLastProducer:20,afterLastProducer:20});
  assertFields(wait.observations[1], {beforeLastProducer:0,afterLastProducer:25});
});
test("ranking never double-counts child phases as independent top-level costs",()=>{
  const r=normalizeInternalReplay(raw());
  assert.deepEqual(rankedSteps(r,"work").map(s=>s.id), ["l0:work"]);
  assert.deepEqual(rankedSteps(r,"wait").map(s=>s.id), ["l0:wait"]);
});
test("block overlap is preserved instead of arranging parallel work into a fake serial timeline",()=>{
  const input=raw();input.steps[0].observations[1].startNs="150";
  const r=normalizeInternalReplay(input),m=stepMetrics(r.steps[0]);
  assert.equal(m.observations[0].end, 180);
  assert.equal(m.observations[1].start, 150);
  assert.equal(m.critical, 50);
});
test("generated clock translations and block ordering preserve measured durations",()=>{
  for(let i=0;i<80;i++){
    const input=raw(),shift=(i%2?-1n:1n)*(2n**60n+BigInt(i)*10007n);
    for(const s of input.steps){for(const o of s.observations){o.startNs=String(BigInt(o.startNs)+shift);o.endNs=String(BigInt(o.endNs)+shift);}if(i%3===0)s.observations.reverse();}
    const r=normalizeInternalReplay(input);
    assertFields(stepMetrics(r.steps[0]), {critical:90,envelope:100,minBlock:80,maxBlock:90,blocks:2});
    assertFields(stepMetrics(r.steps[1]), {critical:25,arrivalSkew:20,maxBlock:40});
    assert.deepEqual(layerGraph(r,"0").edges, [{from:"l0:work",to:"l0:wait"}]);
  }
});
test("capture metadata and renderable root coverage are admitted before replacing the current view",()=>{
  const valid=raw();valid.layers=valid.layers.slice(0,1);
  const capture={source:{path:"saved-tape.bin"},internalReplay:valid};
  assert.equal(normalizeInternalCapture(capture).replay.steps.length, 3);
  assert.throws(()=>normalizeInternalCapture({...capture,source:undefined}));
  assert.throws(()=>normalizeInternalCapture({...capture,source:{path:42}}));
  const absentRoot=raw();absentRoot.layers.unshift({id:"missing",kind:"S"});
  assert.throws(()=>normalizeInternalCapture({...capture,internalReplay:absentRoot}));
  const noParticipants=structuredClone(valid);
  for(const s of noParticipants.steps)for(const o of s.observations)o.participating=false;
  assert.throws(()=>normalizeInternalCapture({...capture,internalReplay:noParticipants}));
});
test("generated invalid render-field types are rejected before mounting",()=>{
  const valid=raw();valid.layers=valid.layers.slice(0,1);
  const admit=value=>normalizeInternalCapture({source:{path:"saved.bin"},internalReplay:value});
  for(const field of ["id","name","kind","fromTap","toTap"]){
    for(const value of [null,false,0,[],{},""]){
      const input=structuredClone(valid);input.steps[0][field]=value;
      assert.throws(()=>admit(input));
    }
  }
  for(const value of ["",false,0,[],{}]){
    const input=structuredClone(valid);for(const step of input.steps.filter(s=>s.parent==null))step.parent=value;
    assert.throws(()=>admit(input));
  }
  for(const field of ["id","kind"])for(const value of [null,false,0,[],{},""]){
    const input=structuredClone(valid);input.layers[0][field]=value;
    assert.throws(()=>admit(input));
  }
  // Missing and explicit-null parents are the same root convention everywhere.
  const missing=structuredClone(valid);delete missing.steps[0].parent;
  assert.equal(admit(missing).replay.steps[0].id, "l0:work");
});
test("invalid dependencies, missing timestamps and duplicate steps are refused",()=>{
  const input=raw();input.steps[1].predecessors=["missing"];
  assert.throws(()=>normalizeInternalReplay(input));
  input.steps[1].predecessors=["l0:work"];input.steps[0].observations[0].startNs="unknown";
  assert.throws(()=>normalizeInternalReplay(input));
  const empty=raw();empty.layers=[];empty.steps=[];
  assert.throws(()=>normalizeInternalReplay(empty));
  const duplicate=raw();duplicate.steps.push(duplicate.steps[0]);
  assert.throws(()=>normalizeInternalReplay(duplicate));
});
