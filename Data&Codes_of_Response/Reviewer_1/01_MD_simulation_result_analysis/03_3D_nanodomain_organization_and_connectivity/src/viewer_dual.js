/* Shared settings and camera, independent frozen MD74 / EXP60 partitions. */
const CompareViewer=(()=>{
"use strict";
const M=typeof module!=="undefined"&&module.exports?require("./scene_model.js"):DomainScene;
const clone=x=>JSON.parse(JSON.stringify(x));
function same(a,b){
 if(typeof a==="number"&&typeof b==="number")return Math.abs(a-b)<1e-9;
 if(a&&b&&typeof a==="object"&&typeof b==="object"){
  const k=Object.keys(a);return k.length===Object.keys(b).length&&k.every(x=>same(a[x],b[x]));
 }return a===b;
}
function aspectFor(ranges,zoom=1){
 const s=ranges.map(r=>r[1]-r[0]),g=Math.cbrt(s.reduce((a,b)=>a*b,1));
 return{x:zoom*s[0]/g,y:zoom*s[1]/g,z:zoom*s[2]/g};
}
function merge(target,patch){
 for(const [k,v] of Object.entries(patch||{}))
  if(v&&typeof v==="object"&&!Array.isArray(v)){target[k]=target[k]||{};merge(target[k],v)}
  else target[k]=v;
 return target;
}
/* Orthographic wheel zoom changes aspectratio, not just camera.eye. */
function viewFromEvent(event,scene,base){
 const next=clone(base);let found=false;
 for(const [k,v] of Object.entries(event)){
  if(k===scene+".camera"){merge(next.camera,v);found=true}
  else if(k.startsWith(scene+".camera.")){
   const parts=k.slice((scene+".camera.").length).split(".");let p=next.camera;
   for(const key of parts.slice(0,-1))p=p[key]||(p[key]={});
   p[parts.at(-1)]=v;found=true;
  }
 }
 const a=event[scene+".aspectratio"];
 if(a&&["x","y","z"].every(k=>Number.isFinite(a[k])&&a[k]>0)){
  next.zoom=Math.cbrt(a.x*a.y*a.z);found=true;
 }
 if(!found)return null;
 for(const k of ["eye","center","up"])if(!["x","y","z"].every(i=>Number.isFinite(next.camera[k]?.[i])))return null;
 if(!["orthographic","perspective"].includes(next.camera.projection?.type))return null;
 return next;
}
function makeComparison(D,options={},selections={},view={camera:M.CAMERA,zoom:1}){
 const scenes=["MD","EXP"].map(name=>M.makeScene(D[name],{...options,domain:selections[name]||0}));
 const ranges=scenes[0].ranges.map((r,k)=>[Math.min(r[0],scenes[1].ranges[k][0]),Math.max(r[1],scenes[1].ranges[k][1])]);
 const data=scenes.flatMap((v,j)=>v.data.map((t,i)=>{
  t.scene=j?"scene2":"scene";t.uid=(j?"EXP":"MD")+"-"+i;
  if(i===1){t.marker.showscale=false;
   if(t.marker.colorbar)Object.assign(t.marker.colorbar,{x:1.01,xpad:0})}
  return t;
 }));
 const S=scenes[0].state;
 const axis=(name,k)=>({visible:S.axes,showgrid:S.axes,showticklabels:S.axes,
  title:{text:S.axes?name+" (nm)":"",font:{size:11}},range:ranges[k],
  showbackground:false,gridcolor:"#e4e9f0",zeroline:false,showspikes:false,tickfont:{size:10}});
 const scene=x=>({domain:{x,y:[0,1]},xaxis:axis("x",0),yaxis:axis("y",1),zaxis:axis("height",2),
  aspectmode:"manual",aspectratio:aspectFor(ranges,view.zoom),camera:clone(view.camera),dragmode:"orbit"});
 // Separate scalar legend keeps the POP reference opaque while fill and edge alpha vary independently.
 // Null coordinates add no physical sites and leave all original trace/click indices intact.
 data.push({type:"scatter3d",scene:"scene2",uid:"shared-pop-colorbar",mode:"markers",
  x:[null],y:[null],z:[null],hoverinfo:"skip",showlegend:false,name:"POP 色标",
  marker:{color:[0],cmin:0,cmax:1,colorscale:D.EXP.colorscale,opacity:1,size:0,
   showscale:S.color==="pop"&&S.body,colorbar:clone(scenes[1].data[1].marker.colorbar||{})}});
 const layout={margin:{l:0,r:S.color==="pop"?90:10,t:54,b:0},paper_bgcolor:"#fff",showlegend:false,
  uirevision:"md-exp-compare-v007",font:{family:"Segoe UI, Microsoft YaHei, sans-serif",color:"#243954"},
  scene:scene([0,.47]),scene2:scene([.53,1]),
  annotations:scenes.map((v,j)=>({xref:"paper",yref:"paper",x:j?.765:.235,y:1.07,xanchor:"center",
   showarrow:false,font:{size:15,color:"#243954"},text:(j?"实验 · 60 畴":"MD · 74 畴")+" · "+v.incident.length+" 对"+
   "<br><span style='font-size:11px;color:#61738a'>"+v.visiblePointCount.toLocaleString()+" 个格点</span>"}))};
 return{data,layout,scenes,ranges,state:S};
}
function init(D,doc=document,plotly=Plotly){
 for(const name of ["MD","EXP"])M.validate(D[name]);
 if(D.MD.vmax!==D.EXP.vmax)throw Error("两侧 POP 色标范围必须一致");
 const get=id=>doc.getElementById(id),plot=get("plot");
 ["plot","factor","factorNumber","color","domainMD","domainEXP","body","edges","cores","numbers","axes","reset",
  "detailMD","detailEXP","motion","colorHint","legendMD","legendEXP","legendWrap","error","status",
  "pointEdgeColor","pointEdgeColorValue","lineStyle",...Object.keys(M.STYLE_RANGES).flatMap(k=>[k,k+"Number"])]
  .forEach(id=>{if(!get(id))throw Error("缺少界面元素："+id)});
 for(const name of ["MD","EXP"]){
  const data=D[name],select=get("domain"+name);
  for(let d=1;d<=data.domainCount;d++){
   const o=doc.createElement("option");o.value=d;o.textContent="畴 "+d;select.appendChild(o);
   const b=doc.createElement("button");b.type="button";b.className="swatch";
   b.style.background=data.domainColors[d-1];b.style.color=data.domainTextColors[d-1];
   b.textContent=d;b.setAttribute("aria-label",name+" 畴 "+d+" 及其邻居");
   b.addEventListener("click",()=>{select.value=String(d);schedule()});get("legend"+name).appendChild(b);
  }
 }
 let view={camera:clone(M.CAMERA),zoom:1},ranges=null,issued=null;
 let busy=false,wantRender=false,wantSync=false,frame=null,ready=false;
 function showError(err){get("error").hidden=false;get("error").textContent="绘图失败："+err.message}
 function readState(){
  const S={factor:Number(get("factor").value),color:get("color").value,
   pointEdgeColor:get("pointEdgeColor").value,lineStyle:get("lineStyle").value};
  for(const k of ["body","edges","cores","numbers","axes"])S[k]=get(k).checked;
  for(const k of Object.keys(M.STYLE_RANGES))S[k]=Number(get(k).value);
  return S;
 }
 function kick(){if(frame===null&&!busy)frame=requestAnimationFrame(pump)}
 function schedule(reset=false){
  if(reset){view={camera:clone(M.CAMERA),zoom:1};wantSync=false}
  wantRender=true;kick();
 }
 function cameraEvent(event){
  for(const scene of ["scene","scene2"]){
   // Suppress exact programmatic echoes, without dropping a new real drag.
   if(issued){const echo=viewFromEvent(event,scene,issued);if(echo&&same(echo,issued))continue}
   const next=viewFromEvent(event,scene,view);
   if(next&&!same(next,view)){view=next;wantSync=true}
  }if(wantSync)kick();
 }
 function updateText(V){
  const S=V.state;
  for(const [j,name] of ["MD","EXP"].entries()){
   const v=V.scenes[j],d=v.state.domain,data=D[name],label=name==="MD"?"MD":"实验";
   get("detail"+name).textContent=d?
    label+" 畴 "+d+"：原始 "+data.allCounts[d-1]+" 点，隐藏界面后 "+data.visibleCounts[d-1]+" 点；"+v.neighbors.length+" 个共面邻畴。":
    label+"："+data.domainCount+" 畴 · "+v.visiblePointCount.toLocaleString()+" 点 · "+(S.edges?data.expectedPairs:0)+" 条连线";
  }
  get("pointEdgeColorValue").textContent=S.pointEdgeColor;get("legendWrap").hidden=S.color!=="domain";
  get("colorHint").textContent=S.color==="domain"?
   "两侧设置与视角同步 · 每畴统一颜色 · 两侧编号和颜色不代表一一对应":
   "两侧共用 POP 开立方色标 0–4.63 · 超范围颜色限幅，原值保留在悬停信息中";
  get("motion").textContent="扩散 "+S.factor.toFixed(2)+" 倍；两侧 core 到原点距离均为原来的 "+(1+S.factor).toFixed(2)+" 倍。畴内部不缩放。";
  get("status").textContent="共用坐标尺度 · MD 381 对 / 实验 234 对 · 拖动任一侧同步旋转、平移和缩放";
 }
 async function pump(){
  frame=null;if(busy)return;busy=true;
  try{
   if(wantRender){
    wantRender=false;wantSync=false;
    const V=makeComparison(D,readState(),{MD:Number(get("domainMD").value),EXP:Number(get("domainEXP").value)},view);
    ranges=V.ranges;issued=clone(view);
    await plotly.react(plot,V.data,V.layout,{responsive:true,displaylogo:false,scrollZoom:true,
     toImageButtonOptions:{format:"png",filename:"MD74_EXP60_"+V.state.color+"_expansion"+V.state.factor,width:2400,height:1350,scale:2}});
    updateText(V);get("error").hidden=true;
    if(!ready){
     plot.on("plotly_relayouting",cameraEvent);plot.on("plotly_relayout",cameraEvent);
     plot.on("plotly_click",event=>{
      const p=event.points?.[0];if(!p)return;
      const name=p.curveNumber<4?"MD":"EXP",i=p.curveNumber%4;
      const d=i===2?p.customdata:i===1?p.customdata?.[0]:null;
      if(Number.isInteger(d)&&d>=1&&d<=D[name].domainCount){get("domain"+name).value=String(d);schedule()}
     });ready=true;
    }
   }else if(wantSync&&ranges){
    wantSync=false;issued=clone(view);const patch={},ratio=aspectFor(ranges,view.zoom);
    for(const scene of ["scene","scene2"]){
     patch[scene+".camera"]=clone(view.camera);patch[scene+".aspectmode"]="manual";patch[scene+".aspectratio"]=clone(ratio);
    }await plotly.relayout(plot,patch);
   }
  }catch(err){showError(err)}
  finally{issued=null;busy=false;if(wantRender||wantSync)kick()}
 }
 function setFactor(raw){
  const a=Number(raw),input=get("factorNumber");
  if(!Number.isFinite(a)||a<0||a>5){input.setCustomValidity("请输入0到5之间的扩散倍数");input.reportValidity();return}
  input.setCustomValidity("");const v=Math.round(a*20)/20;
  get("factor").value=String(v);input.value=v.toFixed(2);schedule();
 }
 function setStyle(key,raw){
  const r=M.STYLE_RANGES[key],a=Number(raw),input=get(key+"Number");
  if(!Number.isFinite(a)||a<r.min||a>r.max){input.setCustomValidity("请输入 "+r.min+" 到 "+r.max+" 之间的数值");input.reportValidity();return}
  input.setCustomValidity("");const v=Math.round(a/r.step)*r.step;
  get(key).value=v.toFixed(r.digits);input.value=v.toFixed(r.digits);schedule();
 }
 get("factor").addEventListener("input",()=>setFactor(get("factor").value));
 get("factorNumber").addEventListener("change",()=>setFactor(get("factorNumber").value));
 for(const key of Object.keys(M.STYLE_RANGES)){
  get(key).addEventListener("input",()=>setStyle(key,get(key).value));
  get(key+"Number").addEventListener("change",()=>setStyle(key,get(key+"Number").value));
 }
 get("pointEdgeColor").addEventListener("input",()=>schedule());
 for(const id of ["color","domainMD","domainEXP","body","edges","cores","numbers","axes","lineStyle"])
  get(id).addEventListener("change",()=>schedule());
 get("reset").addEventListener("click",()=>{
  get("factor").value="1";get("factorNumber").value="1.00";get("factorNumber").setCustomValidity("");
  get("color").value="domain";get("domainMD").value="0";get("domainEXP").value="0";
  for(const k of ["body","edges","cores","numbers","axes"])get(k).checked=M.DEFAULT[k];
  for(const [k,r] of Object.entries(M.STYLE_RANGES)){
   get(k).value=String(M.DEFAULT[k]);get(k+"Number").value=M.DEFAULT[k].toFixed(r.digits);get(k+"Number").setCustomValidity("");
  }get("pointEdgeColor").value=M.DEFAULT.pointEdgeColor;get("lineStyle").value=M.DEFAULT.lineStyle;schedule(true);
 });schedule(true);
 return{schedule,setFactor,setStyle,getView:()=>clone(view)};
}
return{init,makeComparison,aspectFor,viewFromEvent,DEFAULT:M.DEFAULT,CAMERA:M.CAMERA};
})();
if(typeof module!=="undefined"&&module.exports)module.exports=CompareViewer;

