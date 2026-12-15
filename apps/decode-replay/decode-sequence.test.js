import {assertFields} from "./assert-fields.mjs";
import {test} from "node:test";
import assert from "node:assert/strict";
import {normalizeInternalReplay} from "./internal-model.mjs";
import {decodeSequence,decodePosition,seekDecodeStep} from "./decode-sequence.mjs";
const fixture=(count=3,shift=0)=>{
  const layers=Array.from({length:count},(_,i)=>({id:String(i),kind:i%2?"F":"S"}));
  const steps=layers.flatMap((l,i)=>[0,1].map(j=>({id:`l${i}:s${j}`,layer:l.id,parent:null,predecessors:j?[`l${i}:s0`]:[],name:j?"FFN":"Attention",kind:"work",fromTap:"A",toTap:"B",observations:[{block:"0",sm:"2",startNs:String(shift+i*300+j*100),endNs:String(shift+i*300+(j+1)*100),cycles:"100",participating:true}]})));
  steps.push({...steps[0],id:"inner",parent:steps[0].id,name:"Score product",observations:[{...steps[0].observations[0],startNs:String(shift+20),endNs:String(shift+80)}]});
  return normalizeInternalReplay({schema:"qgre.phase-replay.v1",clock:"globaltimer",layers,steps});
};
test("whole decode includes every layer and uses one capture clock, not summed envelopes",()=>{
  const s=decodeSequence(fixture());
  assert.deepEqual(s.layers.map(l=>l.id), ["0","1","2"]);
  assert.deepEqual([s.start,s.end,s.duration], [0,800,800]);
  assert.equal(s.steps.length, 6);
  assert.equal(s.layers[0].substeps.length, 3);
  assert.equal(s.layers[1].start, 300);
  assertFields(decodePosition(s,250), {layer:"1",gap:true,complete:false});
});
test("playback crosses layers, follows internal steps, and stops at the final layer",()=>{
  const s=decodeSequence(fixture());
  assertFields(decodePosition(s,50), {layer:"0",stepId:"l0:s0",complete:false});
  assertFields(decodePosition(s,350), {layer:"1",stepId:"l1:s0",complete:false});
  assertFields(decodePosition(s,750), {layer:"2",stepId:"l2:s1",complete:false});
  assertFields(decodePosition(s,800), {layer:"2",complete:true});
  assert.equal(seekDecodeStep(s,100,1), 300);
  assert.equal(seekDecodeStep(s,300,-1), 100);
});
test("generated token lengths visit every declared layer without resetting the clock",()=>{
  for(let count=1;count<=48;count++){
    const shift=count*10003,s=decodeSequence(fixture(count,shift));
    assert.equal(s.layers.length, count);
    for(let i=0;i<count;i++)assert.equal(decodePosition(s,shift+i*300+50).layer, String(i));
    assert.equal(s.end-s.start, (count-1)*300+200);
    assert.equal(decodePosition(s,s.end).complete, true);
  }
});
test("bystander early arrival does not jump the followed layer ahead of its completion",()=>{
  const r=fixture();r.steps[2].observations.push({...r.steps[2].observations[0],block:"1",start:50,end:70,startNs:"50",endNs:"70"});
  const s=decodeSequence(r);
  assert.equal(decodePosition(s,60).layer, "0");
  assert.equal(s.layers[1].start, 300);
  assert.equal(s.layers[1].earliest, 50);
});
