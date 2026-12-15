/* @ds-bundle: {"format":4,"namespace":"Torad","components":[{"name":"Wordmark"},{"name":"Icon"},{"name":"Fold"},{"name":"Button"},{"name":"TextLink"},{"name":"Choice"},{"name":"Field"},{"name":"Search"},{"name":"Select"},{"name":"Toggle"},{"name":"Status"},{"name":"Notice"},{"name":"EmptyState"},{"name":"Dialog"},{"name":"Row"},{"name":"Readout"},{"name":"Meter"},{"name":"RunProgress"},{"name":"Code"},{"name":"Bar"},{"name":"Stage"},{"name":"Section"},{"name":"Page"},{"name":"Range"},{"name":"Dial"},{"name":"Stepper"},{"name":"Checkbox"},{"name":"IconButton"},{"name":"Chips"},{"name":"Swatch"},{"name":"Ring"},{"name":"Waveform"},{"name":"Bars"},{"name":"Badge"},{"name":"Disclosure"},{"name":"MemoryStudy"},{"name":"Arrive"},{"name":"Worklist"},{"name":"Compare"},{"name":"Inspector"},{"name":"MemoryFigure"},{"name":"FieldArt"},{"name":"Spotlight"},{"name":"StoryShelf"},{"name":"PublicationList"},{"name":"TopicRail"},{"name":"Paper"},{"name":"EvidencePlot"},{"name":"ReleaseLog"},{"name":"ExampleTabs"},{"name":"Opportunities"},{"name":"Composer"},{"name":"Picker"},{"name":"ActionMenu"},{"name":"InlineAction"},{"name":"ToolAction"},{"name":"ContextItem"},{"name":"PromptList"},{"name":"IntervalReview"},{"name":"FloatingBar"}]} */
(function(){
"use strict";
const R=window.React,h=R.createElement, paths={"works":[["path",{"d":"M12 3.5 21 8l-9 4.5L3 8Z"}],["path",{"d":"m3 12 9 4.5 9-4.5"}],["path",{"d":"m3 16 9 4.5 9-4.5"}]],"research":[["path",{"d":"M4 17a8 8 0 1 1 16 0"}],["path",{"d":"m12 17 4.5-6.5"}],["path",{"d":"M3 20.5h18"}]],"search":[["circle",{"cx":"11","cy":"11","r":"6.5"}],["path",{"d":"m16 16 4.5 4.5"}]],"out":[["path",{"d":"m8 16 8-8M9 8h7v7"}]],"prev":[["path",{"d":"m14.5 6-6 6 6 6"}]],"next":[["path",{"d":"m9.5 6 6 6-6 6"}]],"play":[["path",{"d":"M8 5.5v13l11-6.5Z"}]],"pause":[["path",{"d":"M8.5 5.5v13M15.5 5.5v13"}]],"restart":[["path",{"d":"M5 5.5v13"}],["path",{"d":"M19 5.5v13L9 12Z"}]],"sun":[["circle",{"cx":"12","cy":"12","r":"4"}],["path",{"d":"M12 2.5V5M12 19v2.5M2.5 12H5M19 12h2.5M5.3 5.3l1.8 1.8M16.9 16.9l1.8 1.8M5.3 18.7l1.8-1.8M16.9 7.1l1.8-1.8"}]],"moon":[["path",{"d":"M20 14.5A8.5 8.5 0 1 1 9.5 4 7 7 0 0 0 20 14.5Z"}]],"splice":[["path",{"d":"M3 8h5c4 0 4 8 8 8h5"}],["path",{"d":"M3 16h5c1.4 0 2.3-.9 3.1-2.1M21 8h-5c-1.4 0-2.3.9-3.1 2.1"}]],"brain":[["circle",{"cx":"6","cy":"7","r":"2.3"}],["circle",{"cx":"18","cy":"7","r":"2.3"}],["circle",{"cx":"12","cy":"17.5","r":"2.3"}],["path",{"d":"M8.3 7h7.4M7.2 9l3.6 6.4M16.8 9l-3.6 6.4"}]],"check":[["path",{"d":"m5 12.5 4.5 4.5L19 7.5"}]]};
const cx=(...s)=>s.filter(Boolean).join(" ");
function Wordmark({href}){return h(href?"a":"span",{href,className:"tr-mark t-mark","aria-label":"Torad Labs"},"TORAD",h("i",{"aria-hidden":true}),h("span",null,"LABS"))}
function Icon({name,label}){return h("svg",{viewBox:"0 0 24 24",className:"tr-icon",stroke:"currentColor",strokeWidth:"var(--stroke-icon)",strokeLinecap:"round",strokeLinejoin:"round",fill:"none",role:label?"img":undefined,"aria-label":label,"aria-hidden":label?undefined:true},(paths[name]||[]).map(([tag,attr],key)=>h(tag,{...attr,key})))}
const pigments=["Verdigris","Prussian","Ormolu","Vermilion"].map(name=>({name}));
function Fold({assetRoot,images,value,defaultValue="Verdigris",onChange}){
 const [selected,pick]=useChoice(value,defaultValue,onChange);
 const ink=pigments.find(p=>p.name===selected)??pigments[0];
 return h("figure",{className:"tr-fold","data-theme":"temple"},
  h("img",{width:1440,height:1247,src:images?.[ink.name]??assetRoot+"/"+ink.name+".webp",alt:"Pleated torus in "+ink.name}),
  h("figcaption",null,
   h("div",{role:"group","aria-label":"Choose a pigment",className:"tr-pigments"},pigments.map(p=>h("button",{key:p.name,title:p.name,"aria-label":p.name,"aria-pressed":p.name===selected,onClick:()=>pick(p.name),type:"button"},h("i",{style:{backgroundColor:"var(--pig-"+p.name.toLowerCase()+")"}})))),
   h("span",{className:"t-body","aria-live":"polite"},ink.name,h("code",{className:"t-datum"},"--pig-"+ink.name.toLowerCase()))
  )
 );
}
function Button({tone="primary",size="regular",shape="square",busy,disabled,type="button",children,...props}){return h("button",{...props,type,disabled:disabled||busy,"aria-busy":!!busy,className:"tr-btn t-title tr-"+tone+" tr-"+size+" tr-"+shape},children)}
function TextLink({href,children,external,inline=false}){
 return h("a",{href,className:cx("tr-link",inline?"tr-prose-link":"t-title"),"data-external":!!external},children,!inline&&h(Icon,{name:"arrow"}))
}
function useChoice(value,initial,onChange){const [v,set]=R.useState(initial);return [value??v,next=>{if(value===undefined)set(next);onChange?.(next)}]}
function layoutIcon(index){
 const attrs={className:"tr-icon",viewBox:"0 0 24 24",fill:"none",stroke:"currentColor",strokeWidth:"var(--stroke-icon)",strokeLinecap:"round",strokeLinejoin:"round","aria-hidden":true};
 if(index===0)return h("svg",attrs,[[3,3],[13,3],[3,13],[13,13]].map(([x,y],key)=>h("rect",{key,x,y,width:8,height:8,rx:1.25})));
 if(index===1)return h("svg",attrs,h("path",{d:"M3 5h2m4 0h12M3 12h2m4 0h12M3 19h2m4 0h12"}));
 return h("svg",attrs,h("rect",{x:3,y:4,width:18,height:16,rx:1.5}),h("path",{d:"M10 4v16"}))
}
function Choice({label,options,value,defaultValue,onChange,layoutIcons=false}){
 const name=R.useId(),[selected,set]=useChoice(value,defaultValue??options[0],onChange);
 const views=layoutIcons&&options.length===3;
 const group=h("div",{role:"radiogroup","aria-label":label,className:cx("tr-choice t-title",views&&"tr-choice-views")},
   options.map((option,index)=>h("label",{key:option},
     h("input",{type:"radio",name,value:option,checked:selected===option,onChange:()=>set(option)}),
     h("span",null,views&&layoutIcon(index),option))));
 return views?h("div",{className:"tr-view-fit"},group):group
}
function Field({label,hint,error,onChange,type="text",...props}){const id=R.useId(),help=id+"-help";return h("div",{className:"tr-field t-title"},h("label",{htmlFor:id},label),h("input",{...props,id,type,className:"tr-input t-ui","aria-invalid":!!error,"aria-describedby":error||hint?help:undefined,onChange:e=>onChange?.(e.target.value)}),(error||hint)&&h("span",{id:help,className:"t-body",role:error?"alert":undefined},error||hint))}
function Search(p){return h(Field,{...p,type:"search"})}
function Select({label,options,onChange,hint,error,...props}){const id=R.useId(),help=id+"-help";return h("div",{className:"tr-field t-title"},h("label",{htmlFor:id},label),h("select",{...props,id,"aria-invalid":!!error,"aria-describedby":error||hint?help:undefined,className:"tr-input t-ui",onChange:e=>onChange?.(e.target.value)},options.map(x=>h("option",{key:x,value:x},x))),(error||hint)&&h("span",{id:help,className:"t-body",role:error?"alert":undefined},error||hint))}
function Toggle({label,checked,defaultChecked=false,onChange,disabled}){const [on,set]=useChoice(checked,defaultChecked,onChange);return h("button",{role:"switch","aria-checked":on,type:"button",className:"tr-toggle t-title",disabled,onClick:()=>set(!on)},h("span",{"aria-hidden":true}),label)}
function Status({tone,working,children}){return h("span",{className:"tr-status t-title","data-tone":tone,"data-working":working?"":undefined},h("i",{"aria-hidden":true}),children)}
function Notice({title,tone,children,action}){return h("div",{className:"tr-note",role:tone==="danger"?"alert":"status"},h(Status,{tone},title),h("div",{className:"t-body"},children),action)}
function EmptyState({title,children,action}){return h("div",{className:"tr-empty"},h("strong",{className:"t-heading"},title),h("div",{className:"t-body"},children),action)}
function Dialog({trigger,title,children,confirm,onConfirm,danger}){const ref=R.useRef(null),id=R.useId();return h(R.Fragment,null,h(Button,{tone:"outline",onClick:()=>ref.current.showModal()},trigger),h("dialog",{ref,className:"tr-dialog","aria-labelledby":id,"aria-describedby":id+"-desc"},h("h2",{id,className:"t-page"},title),h("div",{className:"t-ui",id:id+"-desc"},children),h("div",{className:"tr-line"},h(Button,{tone:"quiet",onClick:()=>ref.current.close()},"Cancel"),h(Button,{tone:danger?"danger":"primary",disabled:!onConfirm,onClick:event=>{ref.current.close();onConfirm(event)}},confirm))))}
function Row({title,detail,end,onClick,selected,expanded,controls}){return h(onClick?"button":"div",{type:onClick?"button":undefined,onClick,"aria-pressed":onClick&&expanded===undefined?selected:undefined,"aria-expanded":onClick?expanded:undefined,"aria-controls":onClick?controls:undefined,className:cx("tr-row",(selected||expanded)&&"tr-selected")},h("span",{className:"tr-name"},h("span",{className:"t-title"},title),detail&&h("span",{className:"t-body"},detail)),end)}
function Readout({value,label,context}){return h("figure",{className:"tr-readout"},h("strong",{className:"t-count"},value),h("figcaption",null,h("div",{className:"t-heading"},label),h("div",{className:"t-meta"},context)))}
function Meter({label,value,max}){
 if(!Number.isFinite(value)||!Number.isFinite(max)||max<=0||value<0)return h("span",{className:"t-title"},label," · No reading");
 return h("label",{className:"tr-meter t-title"},h("span",null,label," ",h("b",{className:"t-code"},value," / ",max),value>max&&h("span",null," · ",value-max," over limit")),h("progress",{value:Math.min(value,max),max,"aria-label":label,"aria-valuetext":value+" of "+max+(value>max?", over limit":"")}))
}
function Code({label,children}){return h("figure",{className:"tr-code"},h("figcaption",{className:"t-title"},label),h("pre",{className:"t-code"},h("code",null,children)))}
function Bar({home,links,current,tools}){return h("header",{className:"tr-bar"},h(Wordmark,{href:home}),h("nav",{"aria-label":"Main",className:"tr-line"},links.map(x=>h("a",{className:"t-title",key:x.href,href:x.href,"aria-current":current===x.label?"page":undefined},x.label))),tools)}
function Stage({title,lead,action,children,embedded=false}){return h("section",{"data-section":"stage","data-asks":"What is this?",className:"tr-stage"},h("div",null,h(embedded?"h2":"h1",{className:"t-display"},title),h("p",{className:"t-lead"},lead),action),children)}
function Section({kind,title,asks,children}){return h("section",{className:"tr-section","data-section":kind,"data-asks":asks},h("h2",{className:"t-section"},title),h(["steps","timeline"].includes(kind)?"ol":"div",{className:"tr-content"},children))}
function Page({kind,bar,children,embedded=false}){return h("div",{"data-page":kind,className:"tr-page t-ui"},bar,h(embedded?"div":"main",{className:"tr-body"},children))}
function signal(mode,amp,hz,phase){
 const count=24,paths=[],tau=2*Math.PI;
 for(let r=0;r<=count;r++){
 const t=r/count,s=t-.5;
 let d="";
 for(let k=0;k<=160;k++){
 const x=k/160, theta=(x*hz+phase)*tau+s*2.7;
 const y=mode===1?2/Math.PI*Math.asin(Math.sin(theta)):mode===2?Math.tanh(3.4*Math.sin(theta)):Math.sin(theta);
 const spread=.7+.3*Math.cos(s*5.8);
 const env=.23+.77*Math.pow(Math.sin(x*Math.PI),.65);
 const pos=90-(y*spread+Math.sin(x*4*Math.PI+phase*tau-s*1.4)*s*.42)*env*amp*.86;
 d+=(k?'L':'M')+(x*600).toFixed(2)+' '+pos.toFixed(2);
 }
 paths.push({d,opacity:"calc(var(--ink-wave) + (1 - var(--ink-wave)) * "+Math.cos(s*3).toFixed(3)+")",w:r===0||r===count?"var(--stroke-wave)":"var(--stroke-key)",t});
 }
 return paths
}
function dialMarks(value){return Array.from({length:51},(_,i)=>{const a=(i*5.4-135)*Math.PI/180,s=Math.sin(a),c=Math.cos(a),l=i%5===0?79:84;return {d:'M'+(100+s*l).toFixed(2)+' '+(100-c*l).toFixed(2)+'L'+(100+92*s).toFixed(2)+' '+(100-92*c).toFixed(2),active:i*2<=value,weight:i%5===0?"var(--stroke-major)":"var(--stroke-minor)"}})}
function Range({label,min=0,max=100,step=1,unit="",value,defaultValue=min,onChange}){
 const [v,choose]=useChoice(value,defaultValue,onChange);
 return h("label",{className:"tk-scale t-title"},h("span",null,label,h("output",{className:"t-output"},v+unit)),h("input",{type:"range",min,max,value:v,step,"aria-label":label,"aria-valuetext":v+unit,onChange:e=>choose(+e.target.value)}))
}
function quantity(label,control){return h("div",{className:"tk-quantity"},h("span",{className:"t-title","aria-hidden":true},label),control)}
function Dial({label,value,defaultValue=50,onChange}){
 const [v,set]=useChoice(value,defaultValue,onChange),drag=R.useRef(null),bounded=n=>set(Math.max(0,Math.min(100,Math.round(n))));
 return quantity(label,h("div",{className:"tk-dial"},h("svg",{viewBox:"0 0 200 200","aria-hidden":true},dialMarks(v).map((x,i)=>h("path",{key:i,d:x.d,stroke:x.active?"var(--cta-fill)":"var(--boundary)",opacity:x.active?1:"var(--ink-soft)",strokeWidth:x.weight,strokeLinecap:"round"}))),
 h("div",{className:"tk-knob",role:"slider",tabIndex:0,"aria-label":label,"aria-valuemin":0,"aria-valuemax":100,"aria-valuenow":v,"aria-valuetext":v+"%",
 onPointerDown:e=>{e.currentTarget.setPointerCapture(e.pointerId);drag.current=[e.clientY,v];e.currentTarget.focus()},
 onPointerMove:e=>{if(drag.current)bounded(drag.current[1]+(drag.current[0]-e.clientY)*.7)},
 onLostPointerCapture:()=>{drag.current=null},onPointerUp:()=>{drag.current=null},onPointerCancel:()=>{drag.current=null},
 onKeyDown:e=>{const n={ArrowLeft:v-1,ArrowDown:v-1,ArrowRight:v+1,ArrowUp:v+1,PageUp:v+10,PageDown:v-10,Home:0,End:100}[e.key];if(n!=null){e.preventDefault();bounded(n)}}},h("i",{style:{transform:"rotate("+(2.7*v-135)+"deg)"}}),h("span",null,v,"%"))))
}
function Stepper({label,min=0,max=100,value,defaultValue=min,onChange}){
 const [n,set]=useChoice(value,defaultValue,onChange);
 const control=h("div",{className:"tk-steps",role:"group","aria-label":label},h("button",{type:"button",disabled:n<=min,"aria-label":"Decrease "+label,onClick:()=>set(n-1)},"−"),h("output",{className:"t-code"},n),h("button",{type:"button",disabled:n>=max,"aria-label":"Increase "+label,onClick:()=>set(n+1)},"+"));
 return quantity(label,control)
}
function Checkbox({label,checked,defaultChecked=false,disabled,onChange}){const [v,set]=useChoice(checked,defaultChecked,onChange);return h("label",{className:"tk-check t-title"},h("input",{type:"checkbox",checked:v,disabled,onChange:e=>set(e.target.checked)}),label)}
function IconButton({label,name,pressed,disabled,onClick}){return h("button",{className:"tk-ib",type:"button","aria-label":label,"aria-pressed":pressed,disabled,onClick,title:label},h(Icon,{name}))}
function Chips({label,options,defaultValue=[],value,onChange}){const [v,set]=useChoice(value,defaultValue,onChange);return h("div",{className:"tr-line",role:"group","aria-label":label},options.map(x=>h("button",{key:x,className:"tk-chip t-title",type:"button","aria-pressed":v.includes(x),onClick:()=>set(v.includes(x)?v.filter(y=>x!==y):[...v,x])},v.includes(x)&&h(Icon,{name:"check"}),x)))}
function Swatch({label,color,selected,onClick}){return h("button",{className:"tk-swatch t-title",type:"button","aria-label":label,"aria-pressed":selected,onClick},h("i",{style:{background:color}}),label)}
function Ring({value,label}){if(!Number.isFinite(value)||value<0||value>100)return h("span",{className:"t-title"},label," · No reading");return quantity(label,h("div",{className:"tk-ring",role:"meter","aria-label":label,"aria-valuenow":value,"aria-valuemin":0,"aria-valuemax":100},h("svg",{viewBox:"0 0 84 84","aria-hidden":true},h("circle",{cx:42,cy:42,r:35,fill:"none",stroke:"var(--rule)",strokeWidth:"var(--stroke-ring)"}),h("circle",{cx:42,cy:42,r:35,fill:"none",stroke:"var(--cta-fill)",strokeWidth:"var(--stroke-ring)",strokeLinecap:"round",pathLength:100,strokeDasharray:value+" 100",transform:"rotate(-90 42 42)"})),h("span",{className:"t-heading"},value+"%")))}
function Waveform({amplitude=68,frequency=2,wave="sine",phase=0}){return h("svg",{role:"img", "aria-label":"Simulated "+wave+" wave, "+frequency+" Hz, "+amplitude+"% amplitude",className:"tk-signal",viewBox:"0 0 600 180",preserveAspectRatio:"none"},signal(["sine","triangle","square"].indexOf(wave),amplitude,frequency,phase).map((x,i)=>h("path",{key:i,d:x.d,opacity:x.opacity,stroke:"var(--die-face)",strokeWidth:x.w,fill:"none"})))}
function Bars({label,values,max,draw}){
 if(!values.length||values.some(x=>!Number.isFinite(x)||x<0))return h("span",{className:"t-title"},label," · No readings");
 const data=values;
 const limit=data.reduce((m,v)=>Math.max(m,v),Number.isFinite(max)&&max>0?max:0);
 return h("div",{className:"tk-bars",role:"img","data-draw":draw?"":undefined,"data-zero":data.every(x=>x===0)?"":undefined,
   "aria-label":label+": "+data.join(", ")+(limit?" / "+limit:" (all zero)")},
   data.map((x,i)=>h("i",{key:i,title:String(x),style:{"--v":limit?Math.min(1,x/limit):0,"--i":Math.min(i,11)}})));
}
function Badge({tone,working,children}){return h("span",{className:"tk-badge"},h(Status,{tone,working},children))}
function Disclosure({title,children}){return h("details",{className:"tk-disclose t-ui"},h("summary",{className:"t-heading"},title),h("div",{className:"tk-reveal"},children))}
function Arrive({order=0,as="div",children}){return h(as,{className:"tr-arrive",style:{"--i":Math.min(11,Math.max(0,order))}},children)}
function memoryData(params,bits,count,capacity){
 const weight=params*bits/8,total=count*capacity,per=weight/count,fraction=weight/total,short=weight>total;
 const f=n=>String(Number(n.toFixed(n<1?4:2))),gb=n=>f(n)+" GB";
 const layerStep=count>1?Math.min(59,184/(count-1)):0;
 const planes=Array.from({length:count},(_,i)=>{
  const y=196+((count-1)/2-i)*layerStep;
  const point=(u,v,h=0)=>(220+181*(u-v)).toFixed(2)+" "+(y+77*(u+v-1)+h).toFixed(2);
  const poly=(...coords)=>"M"+coords.join("L")+"Z";
  const s=Math.min(1,fraction),a=point(0,0),b=point(1,0),c=point(1,1),d=point(0,1);
  const cell=(u,v)=>point(.024+.952*u,.024+.952*v);
  let grid="",blocks="",pins="",empty="";
  for(let k=1;k<24;k++){
   const n=k/24;
   const seg=(n<=s?"M"+cell(n,0)+"L"+cell(n,1):"")+"M"+cell(0,n)+"L"+cell(s,n);
   if(k%6===0)blocks+=seg;else grid+=seg;
   if(s<1)empty+=(n>s?"M"+cell(n,0)+"L"+cell(n,1):"")+"M"+cell(s,n)+"L"+cell(1,n);
  }
  for(let k=0;k<24;k++){
   const n=(k+.5)/24;
   pins+="M"+point(n,1,2)+"L"+point(n,1,5)+"M"+point(1,n,2)+"L"+point(1,n,5);
  }
  return {base:poly(a,b,c,d),left:poly(d,c,point(1,1,8),point(0,1,8)),right:poly(c,b,point(1,0,8),point(1,1,8)),
   lit:poly(cell(0,0),cell(s,0),cell(s,1),cell(0,1)),cut:"M"+cell(s,0)+"L"+cell(s,1),pins,grid,blocks,empty:empty||"M0 0",
   opacity:"calc(var(--ink-etched) + (1 - var(--ink-etched)) * "+(i+1)/count+")"};
 });
 return {planes,short,required:f(weight),deviceMemory:gb(capacity),pool:gb(total),share:gb(per),spare:gb(Math.abs(total-weight)),
  util:f(100*fraction)+"%",allocated:Math.min(fraction*100,100)+"%",numCards:count,
  chipLabel:count===1?"1 GPU":count+" GPUs",outcome:short?"Shortfall":"Remaining",pLabel:f(params)+"B",format:bits+"-bit",
  description:gb(weight)+" of weights required, "+gb(per)+" required per GPU, "+gb(Math.abs(total-weight))+(short?" over capacity":" remaining"),
  formula:f(params)+"B × "+bits+" bits ÷ 8 = "+gb(weight)};
}
const sizes=[8,12,16,24,32,40,48,64,80,96,128,141,192],depths=[4,8,16,32];
const clamp=(n,upper,fallback)=>Number.isFinite(n)?Math.min(upper,Math.max(1,Math.round(n))):fallback;
function configuration({parameters,bits,devices,capacityGB}={}){
 return {parameters:clamp(parameters,180,70),bits:depths.includes(bits)?bits:8,devices:clamp(devices,8,4),capacityGB:sizes.includes(capacityGB)?capacityGB:24}
}
function diagram(v,selected){
 const focus=Number.isInteger(selected)&&selected>=0&&selected<v.numCards?selected:null;
 const summary=focus==null?v.description:"GPU "+(focus+1)+": "+v.share+" required, "+v.deviceMemory+" available. "+v.description;
 return h("svg",{className:"ms-diagram",viewBox:"0 0 440 400",role:"img","aria-label":summary},
  h("path",{d:"M39 90V309 M401 90V309 M220 15V386 M23 196h32m-16-5v10 M385 196h32m-16-5v10",fill:"none",stroke:"var(--die-edge)",strokeDasharray:"var(--stroke-dash)",strokeWidth:"var(--stroke-axis)"}),
  v.planes.map((p,i)=>h("g",{key:i,opacity:focus===null?p.opacity:i===v.numCards-1-focus?1:"var(--ink-dim)"},
   h("path",{d:p.left,fill:"var(--die-line)",stroke:"var(--die-edge)",strokeWidth:"var(--stroke-axis)"}),
   h("path",{d:p.right,fill:"var(--bench-screen)",stroke:"var(--die-edge)",strokeWidth:"var(--stroke-axis)"}),
   h("path",{d:p.pins,fill:"none",stroke:"var(--die-face)",strokeWidth:"var(--stroke-key)",opacity:"var(--ink-pin)"}),
   h("path",{d:p.base,fill:"var(--die-free)",stroke:"var(--die-face)",strokeWidth:"var(--stroke-axis)"}),
   h("path",{d:p.empty,fill:"none",stroke:"var(--die-edge)",strokeWidth:"var(--stroke-fine)",opacity:"var(--ink-glass)"}),
   h("path",{d:p.lit,fill:"var(--die-face)",stroke:"none",strokeWidth:0,opacity:p.opacity}),
   h("path",{d:p.grid,fill:"none",stroke:"var(--die-line)",strokeWidth:"var(--stroke-fine)",opacity:"var(--ink-muted)"}),
   h("path",{d:p.blocks,fill:"none",stroke:"var(--die-line)",strokeWidth:"var(--stroke-key)",opacity:"var(--ink-solid)"}),
   h("path",{d:p.cut,fill:"none",stroke:"var(--bench-light)",strokeWidth:"var(--stroke-key)"}))));
}
function MemoryFigure({value,selected}){
 const {parameters,bits,devices,capacityGB}=configuration(value);
 const v=memoryData(parameters,bits,devices,capacityGB);
 return h("figure",{className:"tr-study tr-figure","data-short":v.short},diagram(v,selected),
  h("figcaption",{className:"ms-pair t-datum"},h("span",null,selected==null?v.chipLabel:"GPU "+(clamp(selected+1,devices,1))+" of "+devices),h("span",{className:"ms-pct"},v.util+" required")));
}
function MemoryStudy({parameters=70,bits=8,devices=4,capacityGB=24,value,onChange}){
 const start=configuration({parameters,bits,devices,capacityGB});
 const [chosen,update]=useChoice(value,start,onChange);
 const current=configuration(chosen);
 const {parameters:params,bits:depth,devices:count,capacityGB:cap}=current;
 const patch=values=>update({...current,...values});
 const v=memoryData(params,depth,count,cap);
 const node=(className,...children)=>h("div",{className},...children);
 const stat=(name,str,style)=>node(style,h("dt",null,name),h("dd",null,str));
 const chart=diagram(v);
 const live=v.required+" GB of weights. "+count+" "+(count===1?"GPU":"GPUs")+", "+v.share+" required per GPU. "+v.pool+" available. "+v.spare+(v.short?" short.":" remaining.");
 const results=node("ms-read",h("h2",null,"Model weights"),
  h("div",{className:"ms-result"},v.required,h("span",null,"GB")),
  h("dl",{className:"ms-stats"},stat("Required per GPU",v.share),stat("Capacity",v.pool),stat(v.outcome,v.spare,"ms-spare")));
 const usage=node("ms-usage",node("ms-pair",h("span",null,v.chipLabel+" × "+v.deviceMemory),h("span",{className:"ms-pct"},v.util+" required")),
  h(Meter,{label:v.util+" required",value:Math.min(params*depth/8,count*cap),max:count*cap}));
 const reset=h("button",{type:"button",className:"ms-reset",onClick:()=>update(start)},
  h("svg",{className:"tr-icon",viewBox:"0 0 24 24",fill:"none",stroke:"currentColor",strokeWidth:"var(--stroke-icon)",strokeLinecap:"round",strokeLinejoin:"round","aria-hidden":true},h("path",{d:"M3.5 11A8.5 8.5 0 1 1 5 17M3.5 4v7H10"})),"Reset");
 const controls=node("ms-controls",node("ms-pair ms-heading",h("h3",null,"Configuration"),reset),
  h("div",{className:"ms-param",style:{"--ms-pct":(params-1)/179*100+"%"}},h(Range,{label:"Parameters",min:1,max:180,unit:"B",value:params,onChange:value=>patch({parameters:value})})),
  node("ms-bits",h("span",null,"Weight precision"),h(Choice,{label:"Weight precision",options:depths.map(n=>n+"-bit"),value:v.format,onChange:d=>patch({bits:parseInt(d,10)})})),
  node("ms-device",h(Stepper,{label:"GPU count",value:count,min:1,max:8,onChange:n=>patch({devices:n})})),
  node("ms-device ms-select",h(Select,{label:"Memory per GPU",options:sizes.map(n=>n+" GB"),value:v.deviceMemory,onChange:size=>patch({capacityGB:parseInt(size,10)})})));
 return h("section",{className:"tr-study","data-short":v.short,"aria-label":"Model weight memory estimate"},
  h("span",{className:"tr-sr",role:"status","aria-live":"polite","aria-atomic":true},live),
  node("ms-layout",node("ms-figure",node("ms-main",results,node("ms-plot",chart)),usage),controls),
  node("ms-formula",h("code",null,v.formula),h("span",null,"Even split. Excludes KV cache, quantization metadata and runtime overhead.")));
}

// One worklist, two domains: filters operate on data, not rendered labels.
function Worklist({label,items,filters,view,onChange,onAction,empty="No items yet"}){
 const region=R.useId();
 const [v,send]=useChoice(view,{query:"",filter:"All",selected:""},onChange);
 const patch=x=>send({...v,...x});
 const choices=[...new Set(["All",...filters])];
 const filter=choices.includes(v.filter)?v.filter:"All";
 const q=v.query.trim().toLowerCase();
 const rows=items.filter(x=>(filter==="All"||x.status===filter)&&[x.title,x.detail,x.status].join(" ").toLowerCase().includes(q));
 return h("section",{className:"tr-worklist","aria-label":label},
  h("div",{className:"tr-filters"},
   h(Search,{label:"Search "+label.toLowerCase(),value:v.query,onChange:query=>patch({query})}),
   choices.length>1&&h(Choice,{label:"Filter "+label.toLowerCase(),options:choices,value:filter,onChange:next=>patch({filter:next})})),
  h("div",{className:"tr-list-count t-meta",role:"status"},rows.length+" of "+items.length+" "+label.toLowerCase()),
  rows.length?rows.map((x,i)=>{
   const expanded=x.id===v.selected,controls=region+"-row-"+i;
   return h("div",{key:x.id,className:"tr-record"},
    h(Row,{title:x.title,detail:x.detail,expanded,controls,onClick:()=>patch({selected:expanded?"":x.id}),
     end:h("span",{className:"tr-row-end"},h(Status,{tone:x.tone,working:x.working},x.status),h(Icon,{name:"next"}))}),
    h("div",{id:controls,hidden:!expanded},expanded&&h("div",{className:"tr-more"},
      h("span",{className:"t-ui"},x.description||x.detail),
      x.action&&onAction&&h(Button,{tone:"outline",onClick:()=>onAction(x.id)},x.action))));
  }):h(EmptyState,{title:items.length?"No matching "+label.toLowerCase():empty,
    action:items.length?h(Button,{tone:"outline",onClick:()=>patch({query:"",filter:"All",selected:""})},"Clear filters"):null},
    items.length?"Try another name or state.":"Items will appear here when added."));
}
// A stable row header anchors every value, even when the table scrolls.
function Compare({label,columns,rows,value,defaultValue,onChange}){
 const [picked,select]=useChoice(value,defaultValue??columns[0],onChange);
 return h("div",{className:"tr-compare",role:"region",tabIndex:0,"aria-label":label+" comparison"},
  h("table",{"aria-label":label},
   h("thead",null,h("tr",null,h("th",{scope:"col",className:"t-title"},"Measure"),columns.map(col=>
    h("th",{key:col,scope:"col","data-on":picked===col},h("button",{type:"button",className:"t-title","aria-pressed":picked===col,onClick:()=>select(col)},col))))),
   h("tbody",null,rows.map(row=>h("tr",{key:row.label},h("th",{scope:"row",className:"t-title"},row.label),
    columns.map((col,i)=>h("td",{key:col,className:"t-code","data-on":picked===col},
     row.fractions&&Number.isFinite(row.fractions[i])&&h("span",{className:"tr-rail","aria-hidden":true},h("i",{style:{transform:"scaleX("+Math.max(0,Math.min(1,row.fractions[i]))+")"}})),
     row.tones?.[i]?h(Status,{tone:row.tones[i]},row.values[i]):row.values[i]??"—")))))));
}
function Inspector({label,items,value,defaultValue,onChange,children}){
 const [choice,choose]=useChoice(value,defaultValue??items[0]?.id,onChange);
 const item=items.find(x=>x.id===choice)??items[0];
 if(!item)return h(EmptyState,{title:"No items"},"There is nothing to inspect.");
 return h("section",{className:"tr-inspector","aria-label":label},
   h("div",{className:"tr-options",role:"group","aria-label":"Select "+label},items.map(x=>
    h("button",{key:x.id,type:"button",className:"t-title","aria-pressed":x.id===item.id,onClick:()=>choose(x.id)},x.name,h(Icon,{name:"next"})))),
   h("div",{className:"tr-detail"},children),
   h("div",{className:"tr-properties","aria-live":"polite","aria-atomic":true},h("strong",{className:"t-heading"},item.name),
    h("dl",null,item.facts.map(f=>h("div",{key:f.label},h("dt",{className:"t-body"},f.label),h("dd",{className:"t-output"},f.value)))),
    item.outcome&&h(Status,{tone:item.tone||"info"},item.outcome)));
}

// A field plate is a drawing, never a chart. Coordinates are local to its SVG viewBox.
const fields=new Map();
function fieldLines(kind){
 if(fields.has(kind))return fields.get(kind);
 const lines=[],tau=Math.PI*2;
 const point=(x,y)=>x.toFixed(1)+" "+y.toFixed(1);
 for(let j=0;j<=68;j++){
  const u=j/68;let d="";
  for(let k=0;k<=156;k++){
   const v=k/156,t=tau*v;let x,y;
   if(kind==="contour"){
    const drift=1-u,radius=34+u*109+Math.sin(3*t+u*3)*14+Math.cos(2*t-u)*10;
    x=260+1.26*radius*Math.cos(t)+52*drift;
    y=183+radius*Math.sin(t)-58*drift+12*Math.sin(t*2);
   }else if(kind==="wave"){
    x=560*v-20;
    y=100+u*174+(Math.sin(t*1.5+u*4)-Math.cos(t*2.1-u*3))*56*Math.sin(Math.PI*v);
   }else if(kind==="orbit"){
    const a=tau*u*.43-.64,w=191*Math.cos(t),z=(36+28*Math.sin(u*Math.PI))*Math.sin(t);
    x=260+w*Math.cos(a)-z*Math.sin(a);y=183+w*Math.sin(a)*.83+z*Math.cos(a);
   }else{
    const a=u*tau,minor=t+.52*Math.sin(3*a),r=133+56*Math.cos(minor)+19*Math.cos(3*a);
    x=260+r*Math.cos(a)*1.08;y=182+r*Math.sin(a)*.64+62*Math.sin(minor)+14*Math.sin(3*a);
   }
   d+=(k?"L":"M")+point(x,y)
  }
  lines.push(d)
 }
 fields.set(kind,lines);return lines
}
function FieldArt({pattern="fold",label}){
 const mode=["wave","orbit","contour"].includes(pattern)?pattern:"fold";
 return h("svg",{className:"tl-art","data-pattern":mode,viewBox:"0 0 520 366",role:label?"img":undefined,"aria-label":label,"aria-hidden":label?undefined:true,focusable:false},
 fieldLines(mode).map((d,i)=>h("path",{key:i,d})))
}
function storyAction(item,onOpen,children,className){
 const props={className,"data-publication-id":item.id};
 if(item.href)return h("a",{...props,href:item.href},children);
 return onOpen?h("button",{...props,type:"button",onClick:()=>onOpen(item.id)},children):h("span",props,children)
}
function Spotlight({label="Featured research",items,value,defaultValue,onChange,onOpen}){
 const [v,set]=useChoice(value,defaultValue??items[0]?.id,onChange);
 if(!items.length)return null;
 const n=Math.max(0,items.findIndex(x=>x.id===v)),item=items[n];
 const move=delta=>set(items[(n+items.length+delta)%items.length].id);
 return h("section",{className:"tl-hero","aria-label":label},
  h("div",{className:"tl-spread"},
   h("div",{className:"tl-deck"},
    h("div",{className:"tl-caption t-output"},item.topic,h("span",null,item.meta)),
    h("div",{"aria-live":"polite","aria-atomic":true},h("h2",null,item.title),h("p",{className:"t-ui"},item.summary)),
    h("div",{className:"tl-controls"},(item.href||onOpen)&&storyAction(item,onOpen,h(R.Fragment,null,item.action||"Read the study",h(Icon,{name:"arrow"})),"tl-link t-title"),
     items.length>1&&h("div",{className:"tl-pair"},h(ToolAction,{label:"Previous feature",icon:"arrow",onClick:()=>move(-1)}),h("span",{className:"t-output"},(n+1)+" / "+items.length),h(ToolAction,{label:"Next feature",icon:"arrow",onClick:()=>move(1)})))),
   h(FieldArt,{pattern:item.pattern})))
}
function StoryShelf({title,items,onOpen}){
 if(!items.length)return null;
 return h("section",{className:"tl-shelf"},h("h2",{className:"t-page"},title),h("div",{className:"tl-covers"},items.map(x=>h("article",{key:x.id},
  storyAction(x,onOpen,h(R.Fragment,null,h(FieldArt,{pattern:x.pattern}),h("span",{className:"t-output"},x.topic),h("strong",{className:"t-heading"},x.title)),"tl-cover")))))
}
function PublicationList({label,items,view,onChange,onOpen}){
 const [s,send]=useChoice(view,{query:"",topic:"All"},onChange),options=["All",...new Set(items.map(x=>x.topic).filter(a=>a&&a!=="All"))];
 const query=s.query.trim().toLowerCase(),topic=options.includes(s.topic)?s.topic:"All";
 const visible=items.filter(x=>(topic==="All"||topic===x.topic)&&[x.title,x.topic,x.credit,x.summary,x.meta].join(" ").toLowerCase().includes(query));
 return h("section",{className:"tl-library","aria-label":label},
  h("div",{className:"tl-filters"},h(Search,{label:"Search "+label.toLowerCase(),value:s.query,onChange:query=>send({topic,query})}),h(Select,{label:"Topic",options,value:topic,onChange:topic=>send({query:s.query,topic})})),
  h("p",{className:"t-output",role:"status"},visible.length+" of "+items.length+" "+label.toLowerCase()),
  visible.length?h("ul",null,visible.map(item=>h("li",{key:item.id},
   storyAction(item,onOpen,h(R.Fragment,null,h("span",{className:"t-output"},item.meta),h("span",{className:"tl-book"},h("strong",{className:"t-heading"},item.title),h("span",{className:"t-meta"},item.credit)),h("span",{className:"t-meta"},item.topic),(onOpen||item.href)&&h(Icon,{name:"next"})),"tl-publication")))):
  h(EmptyState,{title:items.length?"No matching publications":"No publications yet",action:items.length?h(Button,{tone:"outline",onClick:()=>send({topic:"All",query:""})},"Clear filters"):null},items.length?"Try another topic or title.":"The library has no entries."))
}
function TopicRail({label,items,value,defaultValue,onChange}){
 const [v,pick]=useChoice(value,defaultValue??items[0]?.id,onChange);
 return h("div",{className:"tl-topics",role:"group","aria-label":label},items.map(x=>h("button",{type:"button",key:x.id,"aria-pressed":v===x.id,onClick:()=>pick(x.id)},
  h("span",{className:"tl-controls"},h(Icon,{name:x.icon}),h("span",{className:"t-output"},x.count)),
  h("strong",{className:"t-heading"},x.title),h("span",{className:"t-meta"},x.summary))))
}
function Paper({item,sections,children,onBack,backLabel="Back to library",focusTitle=false}){
 const refs=R.useRef([]),uid=R.useId(),heading=R.useRef(null);
 R.useLayoutEffect(()=>{if(focusTitle)heading.current?.focus()},[focusTitle,item.id]);
 function focus(i){const el=refs.current[i];if(el){el.focus({preventScroll:true});el.scrollIntoView?.({block:"nearest"})}}
 return h("article",{className:"tl-paper"},
  onBack&&h("button",{className:"tl-link t-title",type:"button",onClick:onBack},h(Icon,{name:"prev"}),backLabel),
  h("header",null,h("div",{className:"tl-caption t-output"},item.topic,h("span",null,item.meta)),h("h2",{ref:heading,tabIndex:-1},item.title),h("p",{className:"t-lead"},item.summary),h("span",{className:"t-meta"},item.credit)),
  h("div",{className:"tl-reading"},
   h("nav",{"aria-label":"In this article"},sections.map((x,i)=>h("button",{type:"button",key:x.title,className:"t-title","aria-controls":uid+i,onClick:()=>focus(i)},x.title))),
   h("div",null,sections.map((x,i)=>h("section",{key:x.title},h("h3",{className:"t-page",id:uid+i,tabIndex:-1,ref:el=>{refs.current[i]=el}},x.title),typeof x.body==="string"?h("p",{className:"t-read"},x.body):x.body,i===0&&children)))))
}
function EvidencePlot({title,unit,series,caption,value,defaultValue,onChange,backdrop,capacity}){
 const [v,pick]=useChoice(value,defaultValue??series[0]?.id,onChange);
 const data=series.filter(x=>Number.isFinite(x.value)&&x.value>=0);
 const active=data.find(x=>x.id===v)||data[0];
 if(!active)return h(EmptyState,{title:"No readings"},"Supply non-negative measurements with a shared unit.");
 const bounded=Number.isFinite(capacity)&&capacity>0,limit=data.reduce((m,x)=>Math.max(m,x.value),bounded?capacity:0)||1;
 const figure=h("figure",{className:"tl-plot"},
  h("figcaption",null,h("strong",{className:"t-heading"},title),bounded&&h("span",{className:"t-datum tl-ceiling"},capacity+" "+unit+" capacity")),
  h("div",{role:"group","aria-label":title},data.map(x=>h("button",{className:"tl-reading-row",type:"button","aria-pressed":x===active,key:x.id,onClick:()=>pick(x.id)},
   h("span",{className:"t-title"},x.label),h("span",{className:"tl-track","aria-hidden":true},h("i",{style:{transform:"scaleX("+x.value/limit+")"}}),bounded&&h("b",{style:{left:100*capacity/limit+"%"}})),h("span",{className:"t-output"},x.value+" "+unit)))),
  h("div",{className:"tl-finding t-ui",role:"status"},h("strong",null,active.label+" · "+active.value+" "+unit),active.detail),
  h("p",{className:"t-meta"},caption));
 return backing(backdrop,figure,"tr-lens-chart")
}
function ReleaseLog({label,entries}){
 return h("section",{className:"tl-log","aria-label":label},entries.length?entries.map(x=>h("details",{key:x.id},
  h("summary",null,h("span",{className:"t-output"},x.marker),h("strong",{className:"t-heading"},x.title),h(Icon,{name:"next"})),
  h("p",{className:"t-ui"},x.body),x.href&&h(TextLink,{href:x.href},x.linkLabel||"Read more"))):h("p",{className:"t-meta"},"No entries yet."))
}
function ExampleTabs({label,items,value,defaultValue,onChange,children}){
 const [v,set]=useChoice(value,defaultValue??items[0]?.id,onChange),id=R.useId(),tabs=R.useRef([]);
 if(!items.length)return null;
 const index=Math.max(0,items.findIndex(s=>s.id===v)),active=items[index];
 const keydown=e=>{const n=items.length,i=({ArrowLeft:(index-1+n)%n,ArrowRight:(index+1)%n,Home:0,End:n-1})[e.key];if(i==null)return;e.preventDefault();set(items[i].id);tabs.current[i]?.focus()};
 return h("section",{className:"tl-examples"},
  h("div",{role:"tablist","aria-label":label,onKeyDown:keydown},items.map((x,i)=>h("button",{className:"t-title",key:x.id,id:id+"t"+i,role:"tab","aria-selected":i===index,"aria-controls":id+"p"+i,tabIndex:i===index?0:-1,ref:b=>{tabs.current[i]=b},type:"button",onClick:()=>set(x.id)},x.label))),
  items.map((x,i)=>h("div",{role:"tabpanel",hidden:i!==index,key:x.id,id:id+"p"+i,"aria-labelledby":id+"t"+i,tabIndex:0},i===index&&h("div",{className:"tl-example"},
   h("div",null,h("h3",{className:"t-headline"},active.title),h("p",{className:"t-ui"},active.body),active.href&&h(TextLink,{href:active.href},active.action||"Learn more")),children||h(FieldArt,{pattern:active.pattern})))))
}
function Opportunities({label,items}){
 const [selected,choose]=R.useState("All");
 const teams=["All",...new Set(items.map(x=>x.team).filter(x=>x&&x!=="All"))],team=teams.includes(selected)?selected:"All";
 const rows=team==="All"?items:items.filter(x=>x.team===team);
 return h("section",{className:"tl-roles","aria-label":label},
  h("div",{className:"tl-controls"},h(Select,{label:"Team",options:teams,value:team,onChange:choose}),h("span",{role:"status",className:"t-output"},rows.length+" "+(rows.length===1?"role":"roles"))),
  rows.length?rows.map(x=>h("details",{key:x.id},h("summary",null,h("strong",{className:"t-heading"},x.title),h("span",{className:"t-meta"},x.location),h(Icon,{name:"next"})),
   h("p",{className:"t-ui"},x.body),x.href&&h(TextLink,{href:x.href},"View role"))):h("p",{className:"t-ui"},"No open roles."))
}


// Position follows completed work, never an elapsed-time prediction.
let traceGeometry;
function runPaths(){
 if(!traceGeometry)traceGeometry=Array.from({length:15},(_,i)=>{
    const u=(i-7)/7;
    let path="";
    for(let k=0;k<=180;k++){
      const x=k/180,t=x*Math.PI*2;
      const env=Math.sin(Math.PI*x);
      const wave=Math.sin(t*2.35+u*1.15)*36+Math.sin(t*4.15-u*1.95)*19+Math.cos(t*1.4+u*2.5)*9;
      const y=80+env*wave+u*(4+7*Math.sin(t*3));
      path+=(k?"L":"M")+(4*k)+" "+y.toFixed(2)
    }
    return {path,delay:"calc(-"+i+" * var(--time-stagger))"}
  });
 return traceGeometry
}
function RunProgress({label,value,phase,status,steps=[],children}){
 const valid=Number.isFinite(value)&&value>=0&&value<=1;
 if(!valid)return h(Status,{tone:"waiting",working:phase==="running"},label,": ",status);
 const pct=value*100,display=Math.floor(pct);
 const lines=runPaths().map(({path,delay},i)=>h("path",{className:"tr-trace-line",key:i,d:path,style:{animationDelay:delay}}));
 const field={viewBox:"0 0 720 160",preserveAspectRatio:"none"};
 return h("div",{className:"tr-run-stage t-ui","data-phase":phase,"data-theme":"temple"},
  h("div",{className:"tr-run-panel"},
   h("div",{className:"tr-run-summary"},
    h("span",{className:"t-output"},label),
    h("div",{className:"tr-run-number","aria-hidden":true},display,h("span",null,"%")),
    h("span",{className:"t-title tr-run-state",role:"status"},status)),
   h("div",{className:"tr-run-scope",role:"progressbar","aria-label":label,"aria-valuenow":pct,"aria-valuemin":0,"aria-valuemax":100,"aria-valuetext":status+" · "+display+"%"},
    h("div",{className:"tr-run-field","aria-hidden":true},
     h("svg",field,h("path",{className:"tr-trace-grid",d:"M0 80H720 M180 0V160 M360 0V160 M540 0V160"}),lines),
     h("svg",{...field,className:"tr-run-ink",style:{clipPath:"inset(0 "+(100-pct)+"% 0 0)"}},lines),
     h("div",{className:"tr-run-cursor",style:{transform:"translateX("+(pct-100)+"%)"}},h("i"))),
    h("div",{className:"tr-run-track","aria-hidden":true},h("i",{style:{transform:"scaleX("+value+")"}}))),
   steps.length>0&&h("div",{className:"tr-run-steps"},steps.map(({name,state})=>h("div",{key:name,className:"tr-run-step","data-state":state,"aria-current":state==="active"?"step":undefined},
    h("span",{className:"tr-run-point","aria-hidden":true},h("svg",{viewBox:"0 0 18 18"},h("path",{d:"M4 9l3 3 7-7"}))),
    h("span",null,name,state==="done"&&h("span",{className:"tr-sr"}," complete"))))),
   children&&h("div",{className:"tr-run-actions"},children)))
}


/* Commands act, pickers retain, context travels with the draft. */
Object.assign(paths,{"down":[["path",{"d":"m6 9 6 6 6-6"}]],"add":[["path",{"d":"M12 5v14M5 12h14"}]],"remove":[["path",{"d":"M6 6l12 12M18 6 6 18"}]],"send":[["path",{"d":"M12 19V5m-6 6 6-6 6 6"}]],"stop":[["path",{"d":"M6 6h12v12H6Z"}]],"insert":[["path",{"d":"M18 6 6 18m10 0H6V8"}]],"chart":[["path",{"d":"M3 18V6m0 12h18M6 13l4-5 5 4 5-7"}]],"note":[["path",{"d":"M5 3h14v13l-5 5H5Zm9 18v-5h5M8 8h8m-8 4h5"}]],"pin":[["path",{"d":"M9 4h6m-5 0-1 7-3 3v1h12v-1l-3-3-1-7m-2 11v6"}]],"attach":[["path",{"d":"m9 12 6.3-6.3a3.25 3.25 0 0 1 4.6 4.6L11 19.2a5 5 0 0 1-7.1-7.1l9-9M7.5 14l7.2-7.2"}]],"arrow":[["path",{"d":"M4 12h16m-6-6 6 6-6 6"}]],"more":[["circle",{"cx":5,"cy":12,"r":1,"fill":"currentColor"}],["circle",{"cx":12,"cy":12,"r":1,"fill":"currentColor"}],["circle",{"cx":19,"cy":12,"r":1,"fill":"currentColor"}]]});
function backing(image,control,kind){
 if(!image)return control;
 return h("div",{className:cx("tr-lens",kind)},h("img",{src:image,alt:"",decoding:"async",draggable:false}),control)
}
function FloatingBar({label,children}){
 return h("div",{className:"tr-float",role:"group","aria-label":label},children)
}
function InlineAction({icon,children,onClick,disabled}){
 return h("button",{type:"button",className:"tr-inline-act t-title",disabled,onClick},icon&&h(Icon,{name:icon}),h("span",null,children))
}
function ToolAction({icon,label,pressed,onClick,disabled}){
 return h("button",{type:"button",className:"tr-tool-act","aria-label":label,title:label,"aria-pressed":pressed,disabled,onClick},h(Icon,{name:icon}))
}
function ActionMenu({items,onAction,...props}){return h(Popup,{...props,items,choose:onAction})}
function Picker({options,value,defaultValue,onChange,...props}){
 const [id,set]=useChoice(value,defaultValue??"",onChange);
 return h(Popup,{...props,items:options,picking:true,selected:id,choose:set})
}
function Popup({items,label,icon,disabled,picking,selected,choose,placeholder}){
 const id=R.useId(),trigger=R.useRef(null),panel=R.useRef(null),keys=R.useRef({word:"",time:0});
 const [open,show]=R.useState(false),[index,focus]=R.useState(0);
 const ids=items.flatMap((x,i)=>x.disabled?[]:[i]),known=items.findIndex(x=>x.id===selected);
 const current=items[known],off=disabled||!ids.length,role=picking?"listbox":"menu";
 const active=ids.includes(index)?index:ids[0];
 function close(restore){show(false);if(restore)trigger.current?.focus({preventScroll:true})}
 function reveal(last){
  if(off)return;
  focus(last?ids[ids.length-1]:picking&&ids.includes(known)?known:ids[0]);
  keys.current.word="";show(true)
 }
 R.useLayoutEffect(()=>{
  if(!open)return;
  const box=panel.current,anchor=trigger.current;
  if(!box||!anchor||off){show(false);return}
  const doc=anchor.ownerDocument,win=doc.defaultView;
  if(box.showPopover){box.setAttribute("popover","manual");box.showPopover()}
  const align=()=>{
   const a=anchor.getBoundingClientRect(),w=doc.documentElement.clientWidth,H=win.innerHeight;
   const gap=parseFloat(win.getComputedStyle(box).paddingTop);
   const offset=parseFloat(win.getComputedStyle(box).scrollMarginTop)||gap;
   const top=a.top-gap-offset,bottom=H-a.bottom-gap-offset;
   const up=bottom<box.scrollHeight&&top>bottom;
   box.style.maxHeight="min(var(--limit-menu), "+Math.max(0,up?top:bottom)+"px)";
   box.style.left=Math.max(gap,Math.min(a.left,w-box.offsetWidth-gap))+"px";
   box.style.top=(up?a.top-box.offsetHeight-offset:a.bottom+offset)+"px"
  };
  const outside=e=>{if(!box.contains(e.target)&&!anchor.contains(e.target))show(false)};
  const scroll=e=>{if(!box.contains(e.target))align()};
  align();
  const observer=new win.ResizeObserver(align);observer.observe(anchor);observer.observe(box);
  doc.addEventListener("pointerdown",outside,true);doc.addEventListener("focusin",outside,true);
  win.addEventListener("resize",align);doc.addEventListener("scroll",scroll,true);
  return ()=>{observer.disconnect();win.removeEventListener("resize",align);doc.removeEventListener("scroll",scroll,true);doc.removeEventListener("pointerdown",outside,true);doc.removeEventListener("focusin",outside,true)}
 },[open,off]);
 R.useLayoutEffect(()=>{
  if(!open||off)return;
  const el=panel.current?.children[active];el?.focus({preventScroll:true});
  if(el){const box=panel.current;if(el.offsetTop<box.scrollTop)box.scrollTop=el.offsetTop;
   else if(el.offsetTop+el.offsetHeight>box.scrollTop+box.clientHeight)box.scrollTop=el.offsetTop+el.offsetHeight-box.clientHeight}
 },[open,active,off]);
 function key(e){
  const k=e.key,pos=ids.indexOf(active);
  if(k==="Tab"){close(true);return}
  if(k==="Escape"){e.preventDefault();e.stopPropagation();close(true);return}
  if(k==="ArrowDown"||k==="ArrowUp"||k==="Home"||k==="End"){
   e.preventDefault();focus(k==="Home"?ids[0]:k==="End"?ids[ids.length-1]:ids[(pos+(k==="ArrowUp"?-1:1)+ids.length)%ids.length]);return
  }
  if(k.length!==1||k===" "||e.ctrlKey||e.altKey||e.metaKey)return;
  e.preventDefault();const cache=keys.current;
  cache.word=(e.timeStamp-cache.time<700?cache.word:"")+k.toLocaleLowerCase();cache.time=e.timeStamp;
  const hit=ids.find(i=>items[i].label.toLocaleLowerCase().startsWith(cache.word));if(hit!==undefined)focus(hit)
 }
 const value=picking?(current?.label??placeholder??label):label;
 return h("span",{className:"tr-popup"},
  h("button",{ref:trigger,type:"button",disabled:off,className:cx("t-title",icon?"tr-tool-act":"tr-picker-act"),role:picking?"combobox":undefined,
   "aria-label":picking?label+": "+value:label,title:icon?label:undefined,"aria-haspopup":role,"aria-expanded":open,"aria-controls":open?id:undefined,
   onClick:()=>open?close(true):reveal(false),onKeyDown:e=>{if(["ArrowDown","ArrowUp"].includes(e.key)){e.preventDefault();reveal(e.key==="ArrowUp")}}},
   icon?h(Icon,{name:icon}):h(R.Fragment,null,current?.icon&&h(Icon,{name:current.icon}),h("span",null,value),h(Icon,{name:"down"}))),
  open&&h("span",{id,ref:panel,className:"tr-popup-list",role,"aria-label":label,onKeyDown:key},
   items.map((item,i)=>h("button",{key:item.id,type:"button",role:picking?"option":"menuitem",tabIndex:-1,
    "aria-selected":picking?selected===item.id:undefined,disabled:item.disabled,
    className:cx("tr-popup-item t-body",item.danger&&"tr-risk",item.separate&&"tr-divide"),onFocus:()=>focus(i),
    onClick:()=>{close(true);choose(item.id)}},
    item.icon&&h(Icon,{name:item.icon}),h("span",null,item.label,item.detail&&h("span",{className:"t-time"},item.detail)),
    picking&&selected===item.id&&h(Icon,{name:"check"})))))
}
function ContextItem({label,icon="attach",onInspect,onRemove}){
 return h("span",{className:"tr-context-item"},
  h(onInspect?"button":"span",{type:onInspect?"button":undefined,className:"tr-context-main t-body",onClick:onInspect,
   "aria-label":onInspect?"Inspect "+label:undefined,title:onInspect?"Inspect "+label:undefined},h(Icon,{name:icon}),h("span",null,label)),
  onRemove&&h(ToolAction,{icon:"remove",label:"Remove "+label,onClick:onRemove}))
}
function PromptList({prompts,label,onPick}){
 if(!prompts.length)return null;
 return h("div",{className:"tr-prompts",role:"group","aria-label":label},prompts.map((prompt,i)=>
  h("button",{type:"button",key:i,className:"t-meta",onClick:()=>onPick(prompt)},h("span",null,prompt),h(Icon,{name:"insert"}))))
}
function Composer({label,value,onChange,onSubmit,placeholder,context,tools,children,actionLabel="Send",disabled,busy,onStop,error,blocked,submitOnEnter=true,inputRef}){
 const id=R.useId(),area=R.useRef(null),ready=!disabled&&!busy&&!blocked&&value.trim().length>0;
 const bind=R.useCallback(node=>{area.current=node;if(typeof inputRef==="function")inputRef(node);else if(inputRef)inputRef.current=node},[inputRef]);
 R.useLayoutEffect(()=>{
  const node=area.current;
  let width;
  function grow(){node.style.height="auto";node.style.height=node.scrollHeight+"px"}
  grow();const observer=new ResizeObserver(([entry])=>{if(width!==entry.contentRect.width){width=entry.contentRect.width;grow()}});
  observer.observe(node);return ()=>observer.disconnect()
 },[value,placeholder]);
 function submit(){if(!ready)return;area.current?.focus();onSubmit(value)}
 function key(e){
  if(e.key!=="Enter"||e.shiftKey||e.nativeEvent.isComposing||e.keyCode===229||(!submitOnEnter&&!e.ctrlKey&&!e.metaKey))return;
  e.preventDefault();if(!e.repeat)submit()
 }
 return h("div",{className:"tr-compose",role:"group","aria-label":label},
  h("div",{className:"tr-draft","data-error":error?"true":undefined},
   context&&h("div",{className:"tr-attachments"},context),
   h("textarea",{id,ref:bind,value,rows:2,placeholder,disabled,readOnly:!!busy,"aria-label":label,
    "aria-describedby":error||blocked||busy?id+"-status":undefined,"aria-invalid":!!error,
    className:"t-ui",onChange:e=>onChange(e.target.value),onKeyDown:key}),
   h("div",{className:"tr-draft-tools"},
    h("div",{className:"tr-draft-left"},tools??children),
    busy?onStop&&h(ToolAction,{label:"Stop",icon:"stop",onClick:onStop}):blocked?
    h(InlineAction,{onClick:blocked.onResolve,disabled},blocked.action):
    h("button",{type:"button",className:"tr-commit",disabled:!ready,"aria-label":actionLabel,title:actionLabel,onClick:submit},
     h("span",null,h(Icon,{name:"send"}))))),
  (error||blocked||busy)&&h("div",{id:id+"-status",className:"tr-compose-status t-meta",role:error?"alert":"status"},
   error||blocked?.message||"Sending…"))
}

function IntervalReview({label,points,entries,onChange,prompts,backdrop}){
 const [notes,save]=useChoice(entries,[],onChange);
 const [draft,write]=R.useState(""),[kind,setKind]=R.useState("question"),[attached,attach]=R.useState(true);
 const [index,setIndex]=R.useState(null),[inspect,show]=R.useState(false);
 const input=R.useRef(null),log=R.useRef(null),slider=R.useRef(null),id=R.useId(),mask=id+"-area";
 R.useLayoutEffect(()=>{if(log.current)log.current.scrollTop=log.current.scrollHeight},[notes.length]);
 if(!points||points.length<2||points.some((p,i)=>!Number.isFinite(p.value)||!Number.isFinite(p.step)||(i&&p.step<=points[i-1].step)))
  return h("p",{className:"t-meta",role:"status"},"An interval needs at least two readings in step order.");
 const last=points.length-1,at=index===null?last:Math.min(index,last),point=points[at];
 const range="Steps "+points[0].step+"–"+points[last].step,context=label+" · "+range;
 const bounds=points.reduce(([lo,hi],p)=>[Math.min(lo,p.value),Math.max(hi,p.value)],[Infinity,-Infinity]);
 const [lo,hi]=bounds,delta=hi-lo,span=points[last].step-points[0].step;
 const x=p=>100*(p.step-points[0].step)/span,y=p=>delta?88-76*(p.value-lo)/delta:50;
 const d=points.map((p,i)=>(i?"L":"M")+x(p)+" "+y(p)).join("");
 const types=[{id:"question",label:"Question",icon:"research"},{id:"note",label:"Observation",icon:"note"},{id:"next",label:"Follow-up",icon:"arrow"}];
 const mode=types.find(t=>t.id===kind).label;
 function pick(p){write(draft?draft.trimEnd()+" "+p:p);input.current?.focus()}
 function submit(text){
  save([...notes,{text,kind:mode,context:attached?context:undefined}]);write("")
 }
 function selectPointer(e){
  const box=e.currentTarget.parentNode.querySelector(".tr-interval-plot").getBoundingClientRect(),step=points[0].step+span*(e.clientX-box.left)/box.width;
  setIndex(points.reduce((best,p,i)=>Math.abs(step-p.step)<Math.abs(step-points[best].step)?i:best,0))
 }
 const starters=prompts??["Where did "+label.toLowerCase()+" change most?","What happened after the peak?","Which run should we compare?"];
 const toggle=()=>show(open=>!open);
 return h("div",{className:"tr-review"},
  h("div",{className:"tr-review-grid"},
   h("div",{className:"tr-review-source"},
    h("figure",{className:"tr-interval"},
     h("figcaption",null,h("span",{className:"t-heading"},label),h("span",{className:"t-datum"},range)),
     h("div",{className:"tr-sample-line"},h("span",{className:"t-count"},String(point.value)),h("span",{className:"t-meta"},"Step "+point.step),delta>0&&h("span",{className:"tr-bounds t-datum"},h("span",null,"Low ",h("strong",null,String(lo))),h("span",null,"High ",h("strong",null,String(hi))))),
     h("div",{className:"tr-interval-field"},
      h("div",{className:"tr-y-axis t-datum","data-flat":!delta,"aria-hidden":true},h("span",null,hi),delta!==0&&h("span",null,lo)),
      h("div",{className:"tr-interval-plot"},
      h("svg",{viewBox:"0 0 100 100",preserveAspectRatio:"none","aria-hidden":true},
       h("defs",null,h("linearGradient",{id:mask,x1:0,y1:0,x2:0,y2:1},h("stop",{offset:0,stopColor:"var(--die-face)",stopOpacity:"var(--ink-ghost)"}),h("stop",{offset:1,stopColor:"var(--die-face)",stopOpacity:0}))),
       [12,50,88].map(v=>h("path",{key:v,d:"M0 "+v+" H100",stroke:"var(--die-edge)",strokeWidth:"var(--stroke-fine)",vectorEffect:"non-scaling-stroke",strokeDasharray:"var(--stroke-dash)"})),
       h("path",{d:d+" V100 H0Z",fill:"url(#"+mask+")"}),
       h("path",{d,fill:"none",stroke:"var(--die-face)",strokeWidth:"var(--stroke-wave)",vectorEffect:"non-scaling-stroke",strokeLinejoin:"round"})),
      (delta?[hi,lo]:[hi]).map((v,i)=>h("i",{key:i,"data-extreme":i?"low":"high",style:{left:x(points.find(p=>p.value===v))+"%",top:(i?88:delta?12:50)+"%"},"aria-hidden":true})),
      h("i",{className:"tr-cursor-rule",style:{left:x(point)+"%"},"aria-hidden":true}),
      h("i",{className:"tr-sample-marker",style:{left:x(point)+"%",top:y(point)+"%"},"aria-hidden":true})),
     h("div",{className:"tr-interval-axis t-datum"},h("span",null,points[0].step),h("span",null,"Step"),h("span",null,points[last].step))),
     h("input",{type:"range",ref:slider,min:0,max:last,value:at,"aria-label":label+" reading","aria-valuetext":"Step "+point.step+", "+point.value,
      onChange:e=>setIndex(+e.target.value),onPointerDown:e=>{if(e.button!==0)return;e.preventDefault();e.currentTarget.focus();e.currentTarget.setPointerCapture(e.pointerId);selectPointer(e)},
      onPointerMove:e=>{if(e.currentTarget.hasPointerCapture(e.pointerId))selectPointer(e)}})),
    h(FloatingBar,{label:"Reading tools"},
     h("button",{type:"button",className:"tr-inline-act t-title","aria-expanded":inspect,"aria-controls":id,onClick:toggle},
      h(Icon,{name:inspect?"down":"next"}),inspect?"Hide readings":points.length+" readings"),
     h(ActionMenu,{label:"Interval actions",icon:"more",items:[
      {id:"low",label:"Go to lowest",icon:"chart"},{id:"high",label:"Go to highest",icon:"chart"},{id:"last",label:"Go to last reading",icon:"next"}],
      onAction:key=>{setIndex(key==="last"?last:points.findIndex(p=>p.value===(key==="low"?lo:hi)));slider.current?.focus()}})),
    h("div",{id,hidden:!inspect},inspect&&h("table",{className:"tr-readings t-datum","aria-label":context},
     h("thead",null,h("tr",null,h("th",{scope:"col"},"Step"),h("th",{scope:"col"},label))),
     h("tbody",null,points.map((p,i)=>h("tr",{key:p.step,"data-current":at===i},h("th",{scope:"row"},p.step),h("td",null,p.value))))))),
   h("div",{className:"tr-review-notes"},
    h("div",{className:"tr-review-head"},h("strong",{className:"t-page"},"Review notes"),
     notes.length>0&&!draft&&h(InlineAction,{icon:"restart",onClick:()=>{save(notes.slice(0,-1));write(notes[notes.length-1].text);setKind(types.find(t=>t.label===notes[notes.length-1].kind)?.id??kind);attach(!!notes[notes.length-1].context);input.current?.focus()}},"Undo last")),
    h("div",{role:"log","aria-label":"Review notes",className:"tr-review-log",ref:log},
     notes.map((n,i)=>h("div",{key:i},h("span",{className:"t-time"},[n.kind,n.context].filter(Boolean).join(" · ")),h("div",{className:"t-ui"},n.text)))),
    !notes.length&&kind==="question"&&h(PromptList,{label:"Start a question",prompts:starters,onPick:pick}),
    backing(backdrop,h(Composer,{label:"Review draft",value:draft,onChange:write,inputRef:input,onSubmit:submit,actionLabel:"Add to notes",
     placeholder:kind==="question"?"Ask about "+(attached?"this interval":"the run")+"…":kind==="note"?"Describe what you noticed…":"What should we try next?",
     context:attached&&h(ContextItem,{icon:"chart",label:context,onInspect:toggle,onRemove:()=>{attach(false);input.current?.focus()}}),
     tools:h(R.Fragment,null,
      h(ActionMenu,{icon:"add",label:"Add context",items:[{id:"interval",label:range,icon:"chart",disabled:attached},{id:"reading",label:"Insert step "+point.step+" value",icon:"note"}],
       onAction:action=>{if(action==="interval")attach(true);else write(text=>(text?text+" ":"")+label+" at step "+point.step+": "+point.value);input.current?.focus()}}),
      h(Picker,{label:"Entry type",options:types,value:kind,onChange:setKind}))}),"tr-lens-draft"))))
}

window.Torad={FloatingBar,Composer,Picker,ActionMenu,InlineAction,ToolAction,ContextItem,PromptList,IntervalReview,RunProgress,FieldArt,Spotlight,StoryShelf,PublicationList,TopicRail,Paper,EvidencePlot,ReleaseLog,ExampleTabs,Opportunities,Worklist,Compare,Inspector,MemoryFigure,Arrive,MemoryStudy,Range,Dial,Stepper,Checkbox,IconButton,Chips,Swatch,Ring,Waveform,Bars,Badge,Disclosure,Wordmark,Icon,Fold,Button,TextLink,Choice,Field,Search,Select,Toggle,Status,Notice,EmptyState,Dialog,Row,Readout,Meter,Code,Bar,Stage,Section,Page};
})();
