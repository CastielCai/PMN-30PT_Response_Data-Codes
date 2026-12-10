/* Pure scene builder + DOM controls. All adjacency is fixed in original space. */
const DomainScene = (() => {
"use strict";
const CAMERA={eye:{x:1.5,y:-2.1,z:.95},up:{x:0,y:0,z:1},center:{x:0,y:0,z:0},projection:{type:"orthographic"}};
const DEFAULT={factor:1,color:"domain",domain:0,body:true,edges:true,cores:true,numbers:false,axes:true,
 pointSize:2.25,pointEdgeColor:"#25364d",pointEdgeWidth:.3,pointOpacity:1,pointEdgeOpacity:1,lineStyle:"solid",lineWidth:2};
const STYLE_RANGES={pointSize:{min:.5,max:10,step:.25,digits:2},
 pointEdgeWidth:{min:0,max:3,step:.1,digits:1},pointOpacity:{min:0,max:1,step:.05,digits:2},
 pointEdgeOpacity:{min:0,max:1,step:.05,digits:2},
 lineWidth:{min:.5,max:8,step:.25,digits:2}};
const LINE_STYLES=["solid","dash","dot","dashdot","longdash","longdashdot"];
// Independent fill and edge alpha; keep the renderer's global multiplier at 1.
function withAlpha(hex,alpha){
 const rgb=[1,3,5].map(i=>parseInt(hex.slice(i,i+2),16));
 return "rgba("+rgb.join(",")+","+alpha+")";
}
function validate(D){
 const n=D.xyz.length;
 if(n!==D.expectedVisible || D.cores.length!==D.domainCount || D.pairs.length!==D.expectedPairs)throw Error("数据数量不符");
 if(!["domain","pop","normPop","row"].every(k=>D[k].length===n))throw Error("格点数据不一致");
 if(D.domainColors.length!==D.domainCount || new Set(D.domainColors).size!==D.domainCount)throw Error("畴颜色表不完整");
 if(D.pairs.some(([a,b])=>a>=b||a<1||b>D.domainCount)||new Set(D.pairs.map(p=>p.join(","))).size!==D.expectedPairs)throw Error("邻接表不符");
}
function makeScene(D,options={}){
 const S={...DEFAULT,...options};
 if(!Number.isFinite(S.factor)||S.factor<0||S.factor>5)throw Error("扩散倍数需在0到5之间");
 if(!["domain","pop"].includes(S.color))throw Error("未知着色方案");
 if(!Number.isInteger(S.domain)||S.domain<0||S.domain>D.domainCount)throw Error("未知畴编号");
 for(const [key,r] of Object.entries(STYLE_RANGES))if(!Number.isFinite(S[key])||S[key]<r.min||S[key]>r.max)throw Error("样式参数超出范围："+key);
 if(!/^#[0-9a-f]{6}$/i.test(S.pointEdgeColor))throw Error("点边缘颜色格式不正确");
 if(!LINE_STYLES.includes(S.lineStyle))throw Error("未知连线线型");
 const a=S.factor,chosen=S.domain, isPop=S.color==="pop";
 const incident=chosen?D.pairs.filter(p=>p.includes(chosen)):D.pairs;
 const neighbors=chosen?incident.map(p=>p[0]===chosen?p[1]:p[0]):[];
 const ids=chosen?[chosen,...neighbors].sort((a,b)=>a-b):Array.from({length:D.domainCount},(_,i)=>i+1);
 const visible=new Set(ids);
 const cores=D.cores.map(p=>p.map(v=>(1+a)*v));
 const min=[0,0,0],max=[0,0,0];
 const extend=p=>{for(let k=0;k<3;k++){min[k]=Math.min(min[k],p[k]);max[k]=Math.max(max[k],p[k])}};
 const x=[],y=[],z=[],colors=[],custom=[];
 for(let i=0;i<D.xyz.length;i++){
  const d=D.domain[i];if(!visible.has(d))continue;
  const p=D.xyz[i].map((v,k)=>v+a*D.cores[d-1][k]);
  if(S.body){
   extend(p);x.push(p[0]);y.push(p[1]);z.push(p[2]);
   colors.push(isPop?D.normPop[i]:withAlpha(D.domainColors[d-1],S.pointOpacity));
   custom.push([d,D.row[i],D.pop[i]]);
  }
 }
 const lx=[],ly=[],lz=[];
 for(const [d,e] of (S.edges?incident:[])){
  for(const p of [cores[d-1],cores[e-1]]){lx.push(p[0]);ly.push(p[1]);lz.push(p[2])}
  lx.push(null);ly.push(null);lz.push(null);
 }
 const cp=ids.map(d=>cores[d-1]);cp.forEach(extend);
 const ticks=[0,.1,.5,1,2,3,D.vmax];
 const marker={size:S.pointSize,color:colors,opacity:1,
  line:{color:withAlpha(S.pointEdgeColor,S.pointEdgeOpacity),width:S.pointEdgeWidth},showscale:isPop&&S.body};
 if(isPop)Object.assign(marker,{cmin:0,cmax:1,colorscale:D.colorscale.map(([v,c])=>[v,withAlpha(c,S.pointOpacity)]),
  colorbar:{title:{text:"POP / &lt;|P|²&gt;<br>cube-root scale",font:{size:12}},
   tickvals:ticks.map(v=>Math.cbrt(v/D.vmax)),ticktext:["0","0.1","0.5","1","2","3","4.63"],thickness:13,len:.66}});
 const data=[
 {type:"scatter3d",mode:"lines",x:lx,y:ly,z:lz,name:"六近邻共面接触",hoverinfo:"skip",
  line:{color:"#68788f",width:S.lineWidth,dash:S.lineStyle},opacity:.4},
 {type:"scatter3d",mode:"markers",x,y,z,marker,customdata:custom,name:"极化格点",
  hovertemplate:"畴 %{customdata[0]} · 格点 %{customdata[1]}<br>POP %{customdata[2]:.5f}<br>显示位置 (%{x:.2f}, %{y:.2f}, %{z:.2f}) nm<extra></extra>"},
 {type:"scatter3d",mode:S.numbers?"markers+text":"markers",name:"core",
  x:S.cores?cp.map(p=>p[0]):[],y:S.cores?cp.map(p=>p[1]):[],z:S.cores?cp.map(p=>p[2]):[],
  customdata:S.cores?ids:[],text:S.cores?ids.map(String):[],textposition:"top center",textfont:{size:12,color:"#1e293b"},
  marker:{size:chosen?6:4.5,color:ids.map(d=>d===chosen?"#ed7b24":"#1b2b43"),line:{color:"white",width:1.1}},
  hovertemplate:"畴 %{customdata} core<br>显示位置 (%{x:.2f}, %{y:.2f}, %{z:.2f}) nm<extra></extra>"},
 {type:"scatter3d",mode:"markers+text",name:"针尖底部中心",x:[0],y:[0],z:[0],text:["O"],
  textposition:"bottom center",marker:{size:7,color:"#d77b1e",symbol:"diamond"},hovertemplate:"针尖底部中心 O<extra></extra>"}
 ];
 const ranges=min.map((v,k)=>{const pad=Math.max(1.2,(max[k]-v)*.08);return[v-pad,max[k]+pad]});
 const moves=ids.map(d=>Math.hypot(...D.cores[d-1])*a);
 return {data,ranges,state:S,ids,neighbors,incident,visiblePointCount:x.length,
  minMove:Math.min(...moves),maxMove:Math.max(...moves),
  selectedMove:chosen?Math.hypot(...D.cores[chosen-1])*a:null};
}
return {makeScene,validate,DEFAULT,CAMERA,STYLE_RANGES,LINE_STYLES};
})();
if(typeof module!=="undefined"&&module.exports)module.exports=DomainScene;
