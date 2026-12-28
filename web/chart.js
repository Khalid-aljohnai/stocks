// الشارت التفاعلي (Lightweight Charts من TradingView، رخصة Apache 2.0)
const col=n=>{const e=document.createElement('i');e.style.color=`var(--${n})`;document.body.append(e);const c=getComputedStyle(e).color;e.remove();return c},al=(c,a)=>c.replace(/^rgba?\(([^)]+)\)$/,(_,x)=>`rgba(${x.split(',').slice(0,3).join(',')},${a})`);
class StockChart{
 constructor(el,x,row){this.el=el;this.x=x;this.row=row;this.o=Object.assign({type:'candle',tf:'D',rng:250,on:['sma50','sma200','vol','lv','sig']},LS.get('chart',{}));this.cmp=[];this.draw()}
 save(){const{type,tf,rng,on}=this.o;LS.set('chart',{type,tf,rng,on})}
 toggle(k){const s=new Set(this.o.on);s.has(k)?s.delete(k):s.add(k);this.o.on=[...s];this.save();this.draw()}
 set(k,v){this.o[k]=v;this.save();this.draw()}
 destroy(){this.ch?.remove();this.ch=null}
 async compare(id){if(!id){this.cmp=[];return this.draw()}if(id===this.row.id||this.cmp.some(c=>c.id===id)||this.cmp.length>=3)return;this.cmp.push({id,d:(await detail(id)).D});if(this.ch)this.draw()}
 draw(){this.destroy();const L=window.LightweightCharts;if(!L)return;const on=new Set(this.o.on),d=TA.agg(this.x.D,this.o.tf),n=d.c.length,daily=this.o.tf==='D',C={bg:col('bg'),ink:col('ink'),mute:col('mute'),line:col('line'),up:col('up'),dn:col('dn'),a:col('acc'),b:col('sd')},cmp=this.cmp.length>0;
  const sub=cmp?0:(on.has('rsi')?1:0)+(on.has('macd')?1:0);this.el.style.height=(innerWidth<700?360:440)+sub*110+'px';
  const ch=this.ch=L.createChart(this.el,{autoSize:true,layout:{background:{color:C.bg},textColor:C.mute,fontFamily:'"IBM Plex Sans Arabic",Tahoma,sans-serif',panes:{separatorColor:C.line}},grid:{vertLines:{color:al(C.line,.35)},horzLines:{color:al(C.line,.35)}},rightPriceScale:{borderColor:C.line,mode:cmp?2:0},timeScale:{borderColor:C.line,rightOffset:2},localization:{locale:'en-US'},crosshair:{mode:0}});
  const pf=d.c[n-1]<1?{type:'price',precision:4,minMove:.0001}:{type:'price',precision:2,minMove:.01},T=cmp?'line':this.o.type;let S;
  if(T==='candle'){S=ch.addSeries(L.CandlestickSeries,{upColor:C.up,downColor:C.dn,borderVisible:false,wickUpColor:C.up,wickDownColor:C.dn,priceFormat:pf});S.setData(d.t.map((t,i)=>({time:t,open:d.o[i],high:d.h[i],low:d.l[i],close:d.c[i]})))}
  else{S=T==='area'?ch.addSeries(L.AreaSeries,{lineColor:C.a,topColor:al(C.a,.35),bottomColor:al(C.a,.02),priceFormat:pf}):ch.addSeries(L.LineSeries,{color:C.a,lineWidth:2,priceFormat:pf,title:cmp?this.row.id:''});S.setData(d.t.map((t,i)=>({time:t,value:d.c[i]})))}
  this.S=S;const ln=(a,c,o={},p=0)=>{const s=ch.addSeries(L.LineSeries,{color:c,lineWidth:1.5,priceLineVisible:false,lastValueVisible:false,crosshairMarkerVisible:false,...o},p);s.setData(d.t.map((t,i)=>a[i]==null?{time:t}:{time:t,value:a[i]}));return s};
  if(cmp){const pal=[C.b,C.up,C.dn];this.cmp.forEach((k,j)=>{const z=TA.agg(k.d,this.o.tf);ch.addSeries(L.LineSeries,{color:pal[j],lineWidth:2,title:k.id}).setData(z.t.map((t,i)=>({time:t,value:z.c[i]})))})}
  else{for(const[k,f,c]of[['sma20',a=>TA.sma(a,20),C.b],['sma50',a=>TA.sma(a,50),C.a],['sma100',a=>TA.sma(a,100),C.mute],['sma200',a=>TA.sma(a,200),C.ink],['ema9',a=>TA.ema(a,9),C.up],['ema21',a=>TA.ema(a,21),C.dn]])if(on.has(k))ln(f(d.c),c);
   if(on.has('bb')){const b=TA.bb(d.c);ln(b.u,C.mute,{lineStyle:2});ln(b.l,C.mute,{lineStyle:2})}
   const L_=this.x.L,pl=(p,c,t,s=2)=>p&&S.createPriceLine({price:p,color:c,lineWidth:1,lineStyle:s,axisLabelVisible:true,title:t});
   if(on.has('lv')){L_.s.slice(0,2).forEach((z,i)=>pl(z[0],C.up,i?'دعم 2':'دعم'));L_.r.slice(0,2).forEach((z,i)=>pl(z[0],C.dn,i?'مقاومة 2':'مقاومة'))}
   if(on.has('fib'))L_.fib.forEach((p,i)=>pl(p,C.mute,['23.6%','38.2%','50%','61.8%','78.6%'][i],3));
   if(on.has('trend')&&n>60){const a=n-60,y=d.c.slice(a),m=y.length,mx=(m-1)/2,my=y.reduce((p,q)=>p+q)/m;let u=0,w=0;y.forEach((v,i)=>{u+=(i-mx)*(v-my);w+=(i-mx)**2});const b=u/w;ln(d.t.map((_,i)=>i<a?null:my+b*(i-a-mx)),C.b,{lineWidth:2})}
   if(daily&&on.has('sig')&&L.createSeriesMarkers){const seen=new Set,m=this.x.sg.filter(([k])=>SG[k]&&SG[k][1]&&!['hhhl','oversold','overbought'].includes(k)).map(([k,t])=>({t,dir:SG[k][1],k})).filter(z=>{const q=z.t+z.dir;if(seen.has(q)||!d.t.includes(z.t))return false;seen.add(q);return true}).sort((a,b)=>a.t<b.t?-1:1).slice(-8);L.createSeriesMarkers(S,m.map(z=>({time:z.t,position:z.dir>0?'belowBar':'aboveBar',color:z.dir>0?C.up:C.dn,shape:z.dir>0?'arrowUp':'arrowDown'})))}
   if(daily&&on.has('fc')&&this.x.P[20]?.[0]!=null){const last=dnum(d.t[n-1]),m=this.row.m,fut=[];let x=new Date(last);while(fut.length<63){x.setDate(x.getDate()+1);const w=x.getDay();if(m==='sa'?w===5||w===6:w===0||w===6)continue;fut.push(dstr(x))}const p0=d.c[n-1];[[1,C.dn],[2,C.mute],[3,C.up]].forEach(([j,c])=>ch.addSeries(L.LineSeries,{color:c,lineWidth:2,lineStyle:1,priceLineVisible:false,lastValueVisible:true,title:['','الأدنى المتوقع','الوسط','الأعلى المتوقع'][j]}).setData([{time:d.t[n-1],value:p0},...HS.filter(h=>this.x.P[h][j]!=null).map(h=>({time:fut[h-1],value:p0*(1+this.x.P[h][j])}))]))}}
  if(on.has('vol')&&!cmp){const v=ch.addSeries(L.HistogramSeries,{priceScaleId:'v',priceFormat:{type:'volume'},priceLineVisible:false,lastValueVisible:false});v.setData(d.t.map((t,i)=>({time:t,value:d.v[i],color:al(d.c[i]>=d.o[i]?C.up:C.dn,.4)})));ch.priceScale('v').applyOptions({scaleMargins:{top:.82,bottom:0}})}
  let pn=1;if(on.has('rsi')&&!cmp){const s=ln(TA.rsi(d.c),C.a,{lastValueVisible:true,title:'RSI'},pn++);for(const y of[30,70])s.createPriceLine({price:y,color:C.mute,lineWidth:1,lineStyle:2,axisLabelVisible:false})}
  if(on.has('macd')&&!cmp){const m=TA.macd(d.c),h=ch.addSeries(L.HistogramSeries,{priceLineVisible:false,lastValueVisible:false},pn);h.setData(d.t.map((t,i)=>m.h[i]==null?{time:t}:{time:t,value:m.h[i],color:al(m.h[i]>=0?C.up:C.dn,.6)}));ln(m.m,C.a,{title:'MACD'},pn);ln(m.s,C.b,{},pn)}
  ch.panes().forEach((p,i)=>p.setStretchFactor(i?1:4));const r=this.o.rng/(this.o.tf==='W'?5:this.o.tf==='M'?21:1);ch.timeScale().setVisibleLogicalRange({from:Math.max(-1,n-Math.max(r,12)),to:n+(on.has('fc')&&daily&&!cmp?22:2)})}
 shot(){return new Promise(r=>this.ch.takeScreenshot().toBlob(r,'image/png'))}
}
