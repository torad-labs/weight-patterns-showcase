import {assertFields} from "./assert-fields.mjs";
import {test} from "node:test";
import assert from "node:assert/strict";
import {mechanismGraph,mechanismEvidence} from "./mechanism.mjs";
import {normalizeInternalReplay} from "./internal-model.mjs";
import {fitAssembly} from "./model.mjs";
function fixture(kind="S"){
  const steps=[
    ["mixer:0","Q / K / V + RoPE",null],["mixer:2","Attention",null],
    ["main:0","Output projection",null],["main:2","Output fold + residual",null],
    ["main:8","Gate / up projection",null],["main:10","Down projection",null],
    ["main:12","Down fold + residual",null],
    ["gate-up:0","Input stage + norm","main:8"],["gate-up:1","Gate / up weight streams","main:8"],["gate-up:2","Activation + publish","main:8"],
    ["attention-pass0:2","Attend atom","mixer:2"]
  ].map(([id,name,parent],i)=>({id:"l0:"+id,layer:"0",name,kind:"work",description:name,parent:parent?"l0:"+parent:null,predecessors:[],fromTap:"A",toTap:"B",observations:[{block:"0",sm:"2",participating:true,startNs:String(i*100),endNs:String(i*100+50),cycles:"100"}]}));
  return normalizeInternalReplay({schema:"qgre.phase-replay.v1",clock:"globaltimer",layers:[{id:"0",kind}],steps});
}
test("cutaway exposes connected computational parts, storage and residual bypasses",()=>{
  const g=mechanismGraph(fixture(),"0");
  assert.equal(g.nodes.some(n=>n.id==="attention"), true);
  assert.equal(g.nodes.some(n=>n.id==="kv-cache"&&n.shape==="storage"), true);
  assert.equal(g.edges.some(e=>e.from==="input"&&e.to==="post-attention"&&e.payload==="residual"), true);
  assert.equal(g.nodes.find(n=>n.id==="ffn").expandable, true);
  const ids=new Set(g.nodes.map(n=>n.id));
  for(const edge of g.edges){assert.equal(ids.has(edge.from), true);assert.equal(ids.has(edge.to), true);assert.ok((edge.payload.length) > (0));}
});
test("the default cutaway already exposes inner parts and fits their actual rotated extents",()=>{
  const nodes=mechanismGraph(fixture(),"0").nodes;
  assert.equal(nodes.some(n=>n.parentPart==="ffn"&&n.stepId==="l0:gate-up:1"), true);
  for(const [width,height] of [[390,560],[1440,900],[3840,1150]])for(let i=0;i<20;i++){
    const {items}=fitAssembly(nodes,width,height,{yaw:i/10-1,pitch:i/20-.5,explode:i/20,zoom:1});
    for(const item of items)for(const p of item.corners){assert.ok((p.x) >= (0));assert.ok((p.x) <= (width));assert.ok((p.y) >= (0));assert.ok((p.y) <= (height));}
  }
});
test("opening a component reveals real timed substeps before explanatory math",()=>{
  const r=fixture(),g=mechanismGraph(r,"0","ffn");
  assert.ok(g.nodes.filter(n=>n.stepId).map(n=>n.stepId).includes("l0:gate-up:1"));
  const exact=g.nodes.find(n=>n.stepId==="l0:gate-up:1");
  assertFields(mechanismEvidence(r,exact), {kind:"measured",duration:50});
});
test("unseparated softmax operations share the parent observation, never invented individual durations",()=>{
  const r=fixture(),g=mechanismGraph(r,"0","l0:attention-pass0:2");
  for (const id of ["maximum","exponential","probability-sum","weighted-values","normalize"]) assert.ok(g.nodes.some(node => node.id === id), id);
  for(const n of g.nodes){const e=mechanismEvidence(r,n);assert.equal(e.kind, "shared");assert.equal(e.duration, null);assert.equal(e.span, 50);}
});
test("DeltaNet exposes recurrent state instead of inventing an attention cache",()=>{
  const g=mechanismGraph(fixture("D"),"0");
  assert.equal(g.nodes.some(n=>n.id==="recurrent-state"), true);
  assert.equal(g.nodes.some(n=>n.id==="kv-cache"), false);
  assert.equal(g.nodes.find(n=>n.id==="mixer").name, "DeltaNet");
});
test("opening storage keeps codes and scales visible without inventing memory timings",()=>{
  const r=fixture(),g=mechanismGraph(r,"0","kv-cache");
  for (const id of ["key-codes","key-scales","value-codes","value-scales","position-map"]) assert.ok(g.nodes.some(node => node.id === id), id);
  for(const n of g.nodes)assert.equal(mechanismEvidence(r,n).kind, "untimed");
});
test("a missing stamp is untimed, not zero",()=>{
  const r=fixture();r.steps=[];r.byId=new Map();
  const g=mechanismGraph(r,"0");
  for(const n of g.nodes)assert.equal(mechanismEvidence(r,n).duration, null);
});
