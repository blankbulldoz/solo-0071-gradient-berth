const labels={waiting:'待发',leased:'领取中',done:'已提交',running:'运行中',paused:'已暂停',complete:'已完成',created:'建立运行',claimed:'领取分片',expired:'租期到期',submitted:'提交梯度',committed:'归约更新',clipping:'逐样本裁剪',saved:'保存制品'};
const $=id=>document.getElementById(id);
function element(tag,text,cls){const el=document.createElement(tag);el.textContent=text;if(cls)el.className=cls;return el}
function table(where,heads,rows){const root=$(where);root.replaceChildren();if(!rows.length){root.append(element('p','暂无记录','muted'));return}const t=element('table','');const head=element('tr','');for(const h of heads)head.append(element('th',h));const thead=element('thead','');thead.append(head);t.append(thead);const body=element('tbody','');for(const row of rows){const line=element('tr','');for(const cell of row)line.append(element('td',String(cell??'—')));body.append(line)}t.append(body);root.append(t)}
function items(id,values,description,onClick,selected){const root=$(id);root.replaceChildren();if(!values.length)root.append(element('p','尚未登记','muted'));for(const value of values){const b=element('button',value.id,'list-item');b.append(element('small',description(value)));b.setAttribute('aria-current',String(value.id===selected));b.onclick=()=>onClick(value);root.append(b)}}
const fmt=n=>Number(n).toPrecision(5);
function rangeText(r){return r?`[${fmt(r.min)}, ${fmt(r.max)}]`:'—'}
function renderClips(run){
  const summary=$('clip-summary');const root=$('clips');summary.replaceChildren();root.replaceChildren();
  const clips=(run?.history||[]).map(h=>h.clipping).filter(Boolean);
  if(!clips.length){summary.append(element('p',run&&run.plan.clip_norm?'该运行尚无已提交轮次的裁剪证据。':'该运行未启用逐样本裁剪；建立运行时填写裁剪范数上限即可启用。','muted'));return}
  for(const c of clips){
    const line=element('p','clip-line');
    line.append(element('strong',`第 ${c.round} 轮 · 阈值 ${fmt(c.clip_norm)}`));
    line.append(document.createTextNode(`　裁剪行 ${c.clipped_count}/${c.total}　裁剪前范数 ${rangeText(c.norm_before)}　裁剪后 ${rangeText(c.norm_after)}`));
    line.append(document.createTextNode(`　裁剪行前后 ${rangeText(c.clipped_norm_before)} → ${rangeText(c.clipped_norm_after)}`));
    line.append(document.createTextNode(`　证据明细 ${c.evidence_saved} 行${c.truncated?`（预算 ${c.evidence_budget}，已按范数降序截断）`:''}`));
    summary.append(line);
  }
  const rows=clips.flatMap(c=>(c.rows||[]).map(r=>[c.round,r.id,r.shard||'—',fmt(r.norm_before),fmt(r.norm_after),r.scale.toPrecision(4),r.clipped?'已裁剪':'未裁剪']));
  table('clips',['轮次','样本标识','分片','裁剪前范数','裁剪后范数','缩放','状态'],rows);
}
export function render(state,selected,choose,selectArtifact){$('clock').textContent='逻辑时钟 '+state.clock;$('run-count').textContent=state.runs.length;items('runs',state.runs,r=>labels[r.status]+' · 第 '+r.round+' 轮',r=>choose(r.id),selected);items('nodes',state.nodes,n=>'容量 '+n.capacity+' 行',()=>{});items('artifacts',state.artifacts,a=>'完成 '+a.round+' 轮',a=>selectArtifact(a.id));const run=state.runs.find(r=>r.id===selected);const root=$('detail');root.replaceChildren();if(run){root.append(element('h1',run.id+' · '+labels[run.status]));const metrics=element('div','','metrics');for(const [name,value] of [['完成轮次',run.completed+' / '+run.plan.rounds],['待发',run.counts.waiting||0],['领取中',run.counts.leased||0],['已提交',run.counts.done||0]]){const box=element('div','','metric');box.append(element('small',name),element('strong',value));metrics.append(box)}if(run.plan.clip_norm){const box=element('div','','metric');box.append(element('small','逐样本裁剪阈值'),element('strong',fmt(run.plan.clip_norm)));metrics.append(box)}root.append(metrics);const rail=element('div','','rail');for(const s of run.shards)rail.append(element('span','',s.status));root.append(rail)}else root.append(element('h1','等待建立训练运行'),element('p','在右侧登记训练集与节点，再建立训练运行。','muted'));table('shards',['分片','样本数','状态','节点','尝试','截止'],(run?.shards||[]).map(s=>[s.id,s.rows.length,labels[s.status],s.lease?.node,s.attempt,s.lease?.deadline]));table('history',['轮次','样本数','更新前损失','更新后偏置','裁剪行'],(run?.history||[]).map(h=>[h.round,h.gradient.n,fmt(h.gradient.loss),fmt(h.model.bias),h.clipping?h.clipping.clipped_count+'/'+h.clipping.total:'—']));renderClips(run);table('events',['序列','时钟','动作','分片','尝试'],state.events.filter(e=>!run||e.run===run.id).slice(-18).reverse().map(e=>[e.seq,e.clock,labels[e.kind]||e.kind,e.shard,e.attempt]));}
