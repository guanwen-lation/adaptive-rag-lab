"use strict";
(() => {
  const test=ROUTING.holdout, entries=Object.entries(test.cases);
  const label=k=>k===0?"跳过重排":"重排 "+k+" 篇";
  const signed=n=>(n>0?"+":"")+n.toFixed(4);
  const describe=(k,n)=>'<span><i class="tone'+k+'"></i>'+label(k)+' <b>'+n+'</b></span>';
  $("#dotkey").innerHTML=[0,10,20].map(k=>describe(k,test.stats.counts[k])).join("");
  $("#dots").innerHTML=entries.map(([q,c])=>`<button class="tone${c[0]}" data-dot="${q}" aria-label="查询 ${q}，${label(c[0])}" title="#${q} · ${label(c[0])}"></button>`).join("");
  $("#routeid").innerHTML=entries.map(([q])=>"<option>"+q+"</option>").join("");
  for (const b of all("[data-dot]")) {
    const q=b.dataset.dot;
    b.onfocus=b.onmouseenter=()=>$("#dotread").textContent="#"+q+"　"+label(test.cases[q][0])+"　查看预测 ↘";
    b.onclick=()=>{select(q);$("#replay").scrollIntoView()};
  }
  $("#dotread").onclick=()=>select($("#dotread").textContent.match(/#(\d+)/)?.[1]||$("#routeid").value);
  const order=["rrf","tiny20","always10","always20","router"];
  const names=["直接融合 RRF","TinyBERT 固定 20","MiniLM 固定 10","MiniLM 固定 20","V2 按需重排"];
  function stats(split) {
    const s=ROUTING[split].stats;
    active("[data-vset]",$('[data-vset="'+split+'"]'));
    const m=s.means.router;
    $("#vstats").innerHTML=[
      [m.ndcg.toFixed(4),"V2 平均 nDCG@10"],
      [m.depth.toFixed(2)+" 篇","每题平均重排"],
      [((1-m.depth/20)*100).toFixed(1)+"%","相对固定 20 少处理的文档对"],
      [s.counts[0]+" / "+s.n,"跳过重排的查询"]
    ].map(([v,t])=>`<div><strong>${v}</strong><span>${t}</span></div>`).join("");
    $("#finding").textContent=`相对直接融合，平均分差 ${signed(s.delta)}，分组 95% 区间 [${s.ci.map(v=>v.toFixed(4)).join(", ")}]。`+
      (split==="dev"?"此批用于选参，不能当作独立验证。":s.ci[0]>0?"本次区间支持改善。":"区间包含零，未能确认稳定提升。");
    $("#vtable").innerHTML=order.map((key,i)=>{
      const v=s.means[key];
      return `<tr class="${key==="router"?"focus":""}"><td>${names[i]}</td><td>${v.depth.toFixed(2)}</td><td>${v.recall.toFixed(4)}</td><td>${v.rr.toFixed(4)}</td><td>${v.ndcg.toFixed(4)}</td><td>${v.p95?.toFixed(1)??"—"}</td></tr>`;
    }).join("");
    $("#vnote").textContent=`同一批查询中，V2 相对 RRF 有 ${s.wins} 题提高、${s.ties} 题持平、${s.losses} 题下降。随机打乱同一组篇数时，nDCG@10 期望为 ${s.random_mean.toFixed(4)}。文档对减少比例不能当作耗时降幅。`;
  }
  all("[data-vset]").forEach(b=>b.onclick=()=>stats(b.dataset.vset));
  stats("holdout");
  function select(q) {
    const [k,g10,g20,overlap,base,v10,v20,v]=test.cases[q];
    const p=test.stats.penalty;
    $("#routeid").value=q;
    active("[data-example]",$('[data-example="'+q+'"]'));
    $("#reveal").open=false;
    $("#decision").innerHTML=`<div class="row between"><h3>#${q}　两路前十重合 ${overlap} 篇</h3><b>模型选择　${label(k)}</b></div>
    <div class="tablewrap"><table><thead><tr><th>选择</th><th>预测增益</th><th>扣除成本</th><th>决策分数</th></tr></thead><tbody>
    ${[0,g10,g20].map((g,i)=>`<tr class="${k===i*10?"focus":""}"><td>${label(i*10)}</td><td>${signed(g)}</td><td>${(p*i).toFixed(4)}</td><td>${signed(g-p*i)}</td></tr>`).join("")}</tbody></table></div>
    <p class="fine">每 10 篇扣 ${p} 分。只用初排特征预测增益，选决策分数最高的方案。成本系数在验证集上确定。</p>`;
    const best=Math.max(base,v10,v20), chosen=v===best;
    $("#truth").innerHTML=`<div class="truthgrid">${[base,v10,v20].map((n,i)=>`<div><span>${label(i*10)}${i*10===k?" · 已选":""}</span><strong>${n.toFixed(4)}</strong></div>`).join("")}</div>
    <p>相对直接融合，实际 nDCG@10 分差为 ${signed(v-base)}。${chosen?"模型选到了本题最高分的方案。":"本题最佳得分为 "+best.toFixed(4)+"，比所选方案高 "+(best-v).toFixed(4)+"。"}实际分数只用于事后评价。</p>`;
  }
  all("[data-example]").forEach(b=>b.onclick=()=>select(b.dataset.example));
  $("#routeid").onchange=e=>select(e.target.value);select("434");
  function sweep(){
    const cost=Number($("#lambda").value);
    $("#cost").textContent=cost.toFixed(4);
    const items=Object.values(ROUTING.dev.cases);
    const counts=[0,0,0];let total=0;
    for(const c of items){
      const utilities=[0,c[1]-cost,c[2]-2*cost];
      const i=utilities.indexOf(Math.max(...utilities));
      counts[i]++;total+=c[4+i];
    }
    const n=items.length,d=(counts[1]*10+counts[2]*20)/n;
    $("#whatif").innerHTML=counts.map((v,i)=>`<div class="strip"><span>${label(i*10)}</span><div><i style="width:${100*v/n}%"></i></div><b>${v}</b></div>`).join("")+
    `<p>平均 <strong>${d.toFixed(2)}</strong> 篇　 nDCG@10 <strong>${(total/n).toFixed(4)}</strong></p><small>${d>10?"超过选参预算":"符合验证集平均不超过 10 篇的条件"}</small>`;
  }
  $("#lambda").oninput=sweep;
  $("#resetCost").onclick=()=>{$("#lambda").value=ROUTING.dev.stats.penalty;sweep()};sweep();
})();
