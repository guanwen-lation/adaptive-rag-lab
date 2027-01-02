"use strict";
const $ = s => document.querySelector(s);
const all = s => Array.from(document.querySelectorAll(s));
function active(selector, el) {
  all(selector).forEach(btn => btn.setAttribute("aria-pressed",btn===el));
}
function budget(mode) {
  active("[data-mode]", $('[data-mode="'+mode+'"]'));
  const ks=mode==="adaptive"?[40,10,10]:[20,20,20];
  $("#lanes").innerHTML=ks.map((n,i)=>`
    <div class="lane"><div class="row between"><span>查询 ${"ABC"[i]} <em>两路前十有 ${[1,4,7][i]} 篇相同</em></span><b>${n} 篇</b></div>
    <div class="cells" aria-hidden="true">${Array.from({length:40},(_,j)=>'<i class="'+(j<n?"on":"")+'"></i>').join("")}</div></div>`).join("");
  $("#total").textContent=ks.reduce((a,b)=>a+b)+" 篇 · 平均 20";
}
all("[data-mode]").forEach(b=>b.onclick=()=>budget(b.dataset.mode)); budget("adaptive");

const lessons=[
["项目全貌","先把一个问题走完",
`<p>你在图书馆里读到一句科学论断，想找原始论文核对。系统首先找出可能相关的文献，再仔细比较少数候选，最后让语言模型读一段证据回答问题。这就是这里的<strong>检索增强生成（Retrieval-Augmented Generation，RAG）</strong>。</p>
<h3>跟着测试查询 #1241 走</h3>
<p>关键词检索和语义检索各取前 100 篇。两张榜单的前十只重合 1 篇，合并榜单中第一篇标注文献排在第 35。固定只看 20 篇会错过它，分到 40 篇时，重排模型把它提到了第 1 名。</p>
<div class="formula">5,183 篇文档 → 两份候选列表 → 融合前 40 → 选深度 → 重排 → 前十评估</div>
<p>这是结果里的成功个例。系统分配深度时只知道重合数，无法提前知道第 35 名是正确答案。项目用全体查询判断这条规则是否有用。</p>
<h3>从哪一行代码进入？</h3><pre>hits = pipe.retrieve(question)
candidates = hits["rrf"][:depth]
scores = pipe.score(question, candidates)
ranked = rerank(candidates, scores, depth)</pre>
<p><code>answer.py → Demo.ask</code> 中的 hits 是字典。<code>[:depth]</code> 从列表开头取 depth 项。ranked 保存重排后的文档编号。问答演示把首篇片段送入生成模型，实验则用标注评价前十。</p>`,
"把 V1 对照区的预算从自适应切到固定，找出 A 少看的篇数和 B、C 分别多看的篇数。","A 少看 20 篇，B 和 C 各多看 10 篇，总篇数不变。","如何区分检索失败和生成失败？","先看所需证据有没有进入模型实际读到的片段，再核验回答是否忠实表达证据。文档相关也可能截掉关键句。"],
["BM25 词频","同一个词，重复几次才有用？",
`<p>词频（TF）数一篇里出现几次。文档频率（DF）数几篇里出现过。倒排索引（Inverted Index）把词映射到一串文档编号和计数，所以下面列表的长度就是 DF。</p>
<pre># baseline.py · BM25.search
hits = [("D1", 3)]   # red 在 D1 出现三次
df = len(hits)       # 全库只有一篇包含 red
idf = math.log(1 + (n - df + 0.5)/(df + 0.5))</pre>
<div class="formula">N = 3，DF(red) = 1，IDF(red) = ln(4/1.5) ≈ 0.9808
norm = 1 − b + b × 文档长度 / 平均长度
词贡献 = IDF × TF × (k₁ + 1) / (TF + k₁ × norm)</div>
<p>N 是文档总数。逆文档频率（IDF）越高，稀有词的权重越大。k₁ 控制词频饱和速度，b 控制长度调整。每个查询词贡献相加得到文档分数。</p>
<div class="lab"><label for="tf">D1 中 red 出现 <strong id="amount"></strong> 次</label><input id="tf" type="range" min="1" max="20" value="3"><div>D1 = red × TF + apple<br>D2 = green apple　 D3 = blue car</div><p id="tfout"></p></div>
<p>把 b 设为 0，词频项简化为 f(x)=2.2x/(x+1.2)。上下同除以 x，得到 2.2/(1+1.2/x)，当 x 趋向无穷时上限为 2.2。新增一次的贡献会越来越小。</p>`,
"拖动滑块，把 red 从 3 改为 4。D2 的词频没变，为什么得分升高？","全库平均长度从 8/3 增至 3，D2 的长度比下降。b=0.75 时分母随之变小，D2 得分从 0.5235 增至 0.5442。","若 b=0，TF 从 3 增到 4，词频项的相对增长是多少？","1.5714 增至 1.6923，约增长 7.69%。此时 D2 得分不随其他文档长度改变。"],
["向量召回","用方向比较两段文字",
`<p>“car”和“automobile”拼写不同。预训练模型 MiniLM 学过许多文本关系，能把一段文字映射到一组数，叫<strong>嵌入向量（Embedding）</strong>。语义相近的向量可能方向相近，但没有保证。</p>
<div class="formula">cos(q,d) = (q · d) / (‖q‖ × ‖d‖)
q=(3,4)，d=(1,0)，点积=3×1+4×0=3
长度分别为 5 和 1，所以相似度为 3/5 = 0.6</div>
<p>点积（Dot Product）把对应分量相乘再求和。向量除以自身长度，就成为单位向量，这时点积等于余弦相似度（Cosine Similarity）。</p>
<pre># neural.py · Encoder.predict / Pipeline.retrieve
pooled = (out * mask).sum(axis=1) / mask.sum(axis=1)
cosine = self.vectors @ vector</pre>
<p>文本先拆成词元（Token），每个有效词元得到 384 个数。mask 让补齐的空位贡献为零。按词元取平均并归一化后，每篇文献得到一个向量。矩阵有 5,183 行、384 列，乘查询向量一次得到 5,183 个分数。</p>
<p>这种双编码器（Bi-encoder）能预先算好文档向量。模型权重已训练好，本实验只做推理（Inference）。</p>`,
"把 d 改成 (0,2) 再算一次。","点积 8，长度乘积 10，余弦 0.8。","为什么不能直接说稠密检索比 BM25 好？","要看实际任务。测试集里 Dense 的 nDCG@10 为 0.6344，BM25 为 0.6605。专业词的精确匹配有时很重要。"],
["融合与重排","怎样让两张榜单一起投票？",
`<p>BM25 分数和余弦分数的尺度不同。倒数排名融合（Reciprocal Rank Fusion，RRF）只用名次。每一路在前 100 中见到文档时给它一票，缺席的一路贡献为零。</p>
<div class="formula">RRF(d) = Σ 1 / (60 + rank(d))
A 排第 1 和第 5，得 1/61 + 1/65 ≈ 0.0318
B 仅在一路排第 1，得 1/61 ≈ 0.0164</div>
<pre># neural.py · fuse
for rank, doc in enumerate(ranking, 1):
    scores[doc] = scores.get(doc, 0) + 1 / (60 + rank)</pre>
<p><code>enumerate(..., 1)</code> 从 1 开始编号，<code>get(doc, 0)</code> 为新编号提供零初值。把票数从高到低排好，就得到融合榜。</p>
<h3>再让模型同时读问题与文献</h3><p>交叉编码器（Cross-encoder）TinyBERT 把问题与文档拼成一对，输出相关性分数。每一对都要重新算。我们取融合榜前 K 篇，每 10 对一批，按神经分数重新排列。分数可以为负，不能直接当概率。</p>
<p>打开下方 #303。多看的文档可能挤掉本来靠前的证据。文档越长，截在 192 个词元的限制也可能丢掉关键信息。</p>`,
"文档 C 在两路分别排第 10 与第 20，和例子中的 B 谁靠前？","C 得 1/70 + 1/80 ≈ 0.0268，所以 C 在前。","为什么不能用交叉编码器给所有文档预先算好相关性？","分数依赖具体查询与文档的交互，换问题后分数会变。"],
["预算分配","哪些查询该多看 30 篇？",
`<p>假设两路分歧越大，融合榜靠后的位置越可能藏着证据。定义重合数 O 为两路各自前十的交集大小。O 越小，优先级越高。这个假设需要实验检验。</p>
<pre># experiment.py · allocate 的主要步骤
indices.sort(key=lambda i: (rows[i]["overlap"], tie(rows[i])))
depths = [10] * len(rows)
for i in indices[:len(rows)//3]:
    depths[i] = 40</pre>
<p>indices 存行号，排序先看重合数，再用查询编号哈希打破平局。<code>//</code> 表示整除。实验要求批次大小能被 3 整除，避免预算取整带来额外差异。</p>
<div class="formula">300 × 20 = 6,000
100 × 40 + 200 × 10 = 6,000</div>
<p>对照组除了固定深度，还有随机分配（Random）与余弦分差（Gap）。随机组保留篇数比例，去掉重合信号。这种消融实验（Ablation Study）帮助判断收益来自分配信号还是深浅混合。</p>
<p>一次要知道整批查询才能分配。单条在线服务若想照做，需要在验证数据上确定阈值，并额外检查预算漂移。</p>`,
"6 条查询重合数为 [5,1,4,0,7,8]，手算每题的深度。","[10,40,10,40,10,10]。总计 120，平均 20。","能否根据首个正确文档的名次分配深度？","不能。正确名次需要标注，实际请求没有这些答案。使用它会造成数据泄漏。"],
["评价与复试","提高了 0.0135，能下结论吗？",
`<p>假设只有 A、B 两篇相关，前十中只有 B 出现在第 2 名。命中（Hit）是 1，召回率（Recall）是 1/2，倒数排名（RR）也是 1/2。MRR 是各题 RR 的平均值。</p>
<div class="formula">DCG@10 = Σ 相关位置 i 的 1/log₂(i+1)
理想 DCG = 1 + 1/log₂(3)
nDCG@10 = 0.63093 / 1.63093 ≈ 0.3869</div>
<p>归一化折损累计增益（nDCG）把实际得分除以理想得分。最佳排序把两篇都放到最前。越靠后，单篇贡献越小。前十全错则记 0。到 <code>baseline.py → metrics</code> 找到 ranks、dcg 和 ideal。</p>
<h3>从一道题回到 300 道题</h3>
<p>测试集上两种策略使用同一批查询。配对自助法（Paired Bootstrap）有放回地抽取 300 条，每次重新按重合数分配预算，重复 5,000 次，取平均分差的 2.5% 和 97.5% 分位点。</p>
<p>区间为 [−0.0007, 0.0278]，包含零。我们观察到正的平均差值，但现有证据不足以确认稳定改善。对照结果还提示，需要优先检查重排模型本身。测试集已用过，后续调参回到验证集，最终确认要用新留出数据。</p>
<p><a href="https://arxiv.org/abs/2404.18185">阅读 Meng 等的截断研究</a>，对照他们的检索器、重排器和数据集。本项目把已有思路组合成一次小规模实验，不宣称首创。</p>`,
"独立任务：在实验表找出最好的无重排方法，说明它为何值得保留。","RRF 的 0.6809 高于本次所有重排配置，且节省神经重排计算。","复试追问：如何用一分钟介绍项目贡献与局限？","先说等预算问题，再交代两路召回、交集分配与随机对照。报告差值和区间，最后指出整批决策、单一数据集和生成未经系统评测。请用自己的语言重述。"]
];
lessons.push(
["学习重排收益","模型怎样学会跳过重排？",
`<p>假设一篇唯一的相关文献已经排第一，再重排的最好结果也只是保住第一。V2 想学的是：给定初排信号，重排预计能带来多少分数变化？</p>
<h3>训练时怎样造出答案？</h3>
<div class="formula">yₖ = nDCG@10(重排 k 篇) − nDCG@10(直接融合)</div>
<p>每条训练查询都算两次增益，分别对应 k=10、20。负值代表退步。推理时未知真实答案，只看查询词数、榜首是否一致、两路前十交集等 11 个特征。训练时读标注，在线决策不读标注。</p>
<h3>岭回归（Ridge Regression）</h3>
<div class="formula">预测增益 = b + z₁w₁ + … + z₁₁w₁₁
损失 = Σ(真实增益 − 预测增益)² + 50 × Σwⱼ²</div>
<p>每列减训练均值再除以训练标准差，得到 z。w 是特征系数，b 是截距。第一项惩罚预测误差，第二项限制系数过大。50 控制惩罚强度。两个深度各学一组参数，模型用 NumPy 直接求解。</p>
<pre># router.py · fit，Z 的每列均值为零
# 对 W 求导并令导数为零，得到
# (ZᵀZ + 50I)W = Zᵀ(Y − 平均增益)
coef = np.linalg.solve(z.T @ z + 50 * np.eye(11),
                       z.T @ (y-y.mean(axis=0)))</pre>
<p>每行是一道训练题，Z 有 374 行和 11 列，Y 有 374 行和 2 列。I 是单位矩阵，@ 表示矩阵乘法。可在 results/v2/router.json 查看实际参数。</p>`,
"若一篇唯一相关文献从第 3 名到第 1 名，训练目标是多少？","原得分为 1/log₂(4)=0.5，新分为 1，目标为 +0.5。","为什么只在训练集计算标准化参数？","验证集和留出集用于模拟新输入。拟合时偷看它们的分布会破坏隔离。"],
["逐题决策","少算了，是否也排得更好？",
`<p>两种决策都带来额外计算。每 10 篇扣 λ 分，作为对计算成本的偏好。最终配置 λ=0.015，由验证集选出。</p>
<div class="formula">跳过得 0 分
10 篇得 预测增益₁₀ − λ
20 篇得 预测增益₂₀ − 2λ</div>
<pre># router.py · decide
utility = [0., gains[0]-penalty, gains[1]-2*penalty]
depth = (0, 10, 20)[np.argmax(utility)]</pre>
<p>argmax 返回最大值的下标，并列时取更浅的选择。以 #434 为例，两个预测增益是 0.0742、0.1111，扣费后选 20 篇。回放中可以揭晓真实得分。再看 #21 与 #376，找出误判发生在哪一步。</p>
<h3>两组实验要分开读</h3>
<p>V1 比较同一批查询上的等额分配。V2 允许每题跳过，在验证集限制平均最多 10 篇。新留出集平均 5.51 篇。把深度随机打乱可得到同等篇数下的随机期望。若要证明一个选择信号有用，还应考察多批数据的不确定性。</p>
<p>留出数据把共享正例文献的查询分为 119 组。抽样时整组重抽可以保留同组相关性。平均分差为 +0.0096，95% 区间跨零，因此不能断言对新数据稳定有效。</p>`,
"预测增益为 0.02、0.03，λ=0.015 时选多少篇？","三种分数为 0、0.005、0，选 10 篇。","减少 72.4% 的文本对，能说响应时间也降低 72.4% 吗？","不能。检索、生成等步骤仍有成本。表里是重排篇数及前缀计时，完整服务还需要单独实测。"]);
let done=new Set();
try{done=new Set(JSON.parse(localStorage.getItem("rag-lessons")||"[]"))}catch{}
function showLesson(i,scroll=false) {
  const [label,title,html,task,sol,interview,hint]=lessons[i];
  $("#chapters").innerHTML=lessons.map(([name],j)=>`<button aria-pressed="${i===j}"><b>${done.has(j)?"✓":"0"+(j+1)}</b>${name}</button>`).join("");
  all("#chapters button").forEach((b,j)=>b.onclick=()=>showLesson(j,true));
  $("#progress").textContent="已自查 "+done.size+" / "+lessons.length+" 课";
  $("#lesson").innerHTML=`<h2>${title}</h2>${html}<h3>独立练习</h3><p>${task}</p>
  <details><summary>完成后查看解法</summary><p>${sol}</p></details>
  <details><summary>复试追问　${interview}</summary><p>${hint}</p></details>
  <div class="row between lessonEnd"><button id="mark">${done.has(i)?"撤销本课自查":"✓ 我已完成自查"}</button><button class="primary" id="next"></button></div>`;
  $("#mark").onclick=()=>{done.has(i)?done.delete(i):done.add(i);try{localStorage.setItem("rag-lessons",JSON.stringify([...done]))}catch{}showLesson(i)};
  $("#next").textContent=i===lessons.length-1?"查看 V2 实验　→":"下一课　→";
  $("#next").onclick=()=>i===lessons.length-1?$("#study").scrollIntoView():showLesson(i+1,true);
  if (i===1) {
    const update=()=>{
      const t=+$("#tf").value, avg=(t+5)/3;
      const score=(tf,len,df)=>Math.log(4/(df+0.5))*tf*2.2/(tf+1.2*(.25+.75*len/avg));
      $("#amount").textContent=t;
      $("#tfout").textContent=`平均长度 ${avg.toFixed(3)}　D1 得分 ${(score(t,t+1,1)+score(1,t+1,2)).toFixed(4)}　D2 得分 ${score(1,2,2).toFixed(4)}`;
    }; $("#tf").oninput=update;update();
  }
  if(scroll) $("#lesson").scrollIntoView({block:"start"});
}
showLesson(0);
const ids={bm25:"BM25",dense:"Dense 向量",rrf:"RRF 融合",fixed10:"固定 10",fixed20:"固定 20",fixed40:"固定 40",random:"随机分配",gap:"余弦分差",adaptive:"自适应分配"};
function results(split){
  const s=STUDY[split].stats;
  active("[data-set]",$('[data-set="'+split+'"]'));
  $("#results").innerHTML=Object.entries(s.means).map(([key,r])=>`<tr class="${key==="adaptive"?"focus":key==="fixed20"?"ref":""}"><td>${ids[key]}</td><td>${r.depth}</td><td>${r.recall.toFixed(4)}</td><td>${r.rr.toFixed(4)}</td><td>${r.ndcg.toFixed(4)}</td><td>${r.p95?.toFixed(2)??"—"}</td></tr>`).join("");
  $("#conclusion").textContent=`自适应比固定 20 的平均 nDCG@10 高 ${s.delta.toFixed(4)}，配对 95% 区间为 [${s.ci.map(v=>v.toFixed(5)).join(", ")}]。`+(split==="test"?"区间包含零，证据不足以确认稳定提升。直接使用 RRF 的分数最高。":"验证结果仅用于流程检查，最终结论看独立测试。");
  $("#winbar").innerHTML=[s.wins,s.ties,s.losses].map((n,i)=>`<span style="background:${["#00735f","#c9d4ca","#bf5936"][i]};width:${100*n/s.n}%"></span>`).join("");
  $("#counts").innerHTML=`<b>提高 ${s.wins}</b><span>持平 ${s.ties}</span><b class="warning">下降 ${s.losses}</b>`;
  const err=s.errors;
  $("#errors").innerHTML=[["融合前 40 遗漏",err.missing40],["深度截断",err.cut_off],["重排后落榜",err.reranked_out]].map(([t,n])=>`<div class="failure"><span>${t}</span><div><i style="width:${n/(s.n-err.hit)*100}%"></i></div><b>${n}</b></div>`).join("");
}
all("[data-set]").forEach(b=>b.onclick=()=>results(b.dataset.set));results("test");
const cases=STUDY.test.cases;
$("#qid").innerHTML=Object.keys(cases).map(q=>"<option>"+q+"</option>").join("");
function trace(id) {
  $("#qid").value=id;
  active("[data-id]",$('[data-id="'+id+'"]'));
  const c=cases[id], delta=c.adaptive[1]-c.fixed20[1];
  $("#trace").innerHTML=`<b>查询 #${id}　两路前十重合 ${c.o} 篇，分到 ${c.k} 篇。相对固定 20 的分差为 ${delta.toFixed(4)}。</b>
  <div class="tablewrap"><table><thead><tr><th>方法</th><th>首个相关名次</th><th>前十命中</th><th>nDCG@10</th></tr></thead><tbody>${["rrf","fixed10","fixed20","fixed40","adaptive"].map(k=>{
    const [r,v]=c[k];return `<tr class="${k==="adaptive"?"focus":""}"><td>${ids[k]}</td><td>${r||"候选中无标注"}</td><td>${r&&r<=10?"是":"否"}</td><td>${v.toFixed(4)}</td></tr>`}).join("")}</tbody></table></div><p class="fine">融合一行只检查前 40 篇。重排一行只检查相应深度内的文档。重合数相同时按查询编号的哈希值打破平局。</p>`;
}
all("[data-id]").forEach(b=>b.onclick=()=>trace(b.dataset.id));$("#qid").onchange=e=>trace(e.target.value);trace("1241");
const offline=location.hostname!=="127.0.0.1", good=$("#q").value,bad="What is the main function of mitochondria?";
const info="这里回放本机实测的两道示例。切换策略后点查看。自定义问题请在本机运行 learn.bat。";
if(offline){$("#reply").textContent=info;$("#submit").textContent="查看实测回答";$("#q").readOnly=true}
$("#depth").onchange=()=>{$("#reply").textContent=offline?info:""};
$("#good").onclick=()=>{$("#q").value=good;$("#reply").textContent=offline?info:""};
$("#bad").onclick=()=>{$("#q").value=bad;$("#reply").textContent=offline?info:""};
$("#question").onsubmit=async e=>{
  e.preventDefault();
  const out=$("#reply");
  if(offline){
    const auto=$("#depth").value==="auto", direct=$("#q").value===good;
    const answer=auto?(direct?"AMPK":"phospholipid transfer"):(direct?"Mitochondria":"mitochondrial dysfunction");
    const doc=auto?(direct?"38533515":"4701662"):"8551160";
    out.innerHTML="<strong></strong><p></p><p class='warning'></p>";
    out.querySelector("strong").textContent="实测回放　"+answer;
    out.querySelector("p").textContent="重排 "+(auto?0:$("#depth").value)+" 篇，输入来自 SciFact #"+doc+"。";
    out.lastChild.textContent=direct&&!auto?"回答与首篇摘要的表述相符。再切换到 V2 自动，观察跳过重排后首篇是否改变。":"这个回答没有正确回应所问内容。原文中出现过答案的字样，也不代表回答正确。";
    return;
  }
  out.textContent="本机 CPU 正在检索和生成…"; $("#submit").disabled=true;
  try{
    const selected=$("#depth").value;
    const res=await fetch("/ask",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({q:$("#q").value,depth:selected==="auto"?selected:Number(selected)})});
    const data=await res.json();
    if(!res.ok){out.textContent="请输入 1 至 240 个字符的英文问题。";return}
    out.innerHTML="<strong></strong><p class='warning'></p>";
    out.querySelector("strong").textContent="模型回答（待核验）　"+(data.answer||"未生成内容");
    out.querySelector("p").textContent=`两路重合 ${data.overlap} 篇，重排 ${data.depth} 篇。`+(data.gains?"预测增益（10 / 20 篇）为 "+data.gains.map(g=>g.toFixed(4)).join(" / ")+"。":"")+`回答${data.verbatim?"能":"未能"}在首篇片段中逐字找到。词句命中不保证答对。`;
    data.evidence.forEach((r,i)=>{
      const d=document.createElement("details");d.open=i===0;
      const head=document.createElement("summary");head.textContent=(i?"备选":"生成依据")+" · SciFact #"+r.id+" · 融合第 "+r.rrf+" 名 · "+r.title;
      const p=document.createElement("p");p.textContent=r.text;
      d.append(head,p);out.append(d);
    });
  }catch{out.textContent="无法连接本地模型。请检查 learn.bat 窗口是否仍在运行。"}finally{$("#submit").disabled=false}
};
