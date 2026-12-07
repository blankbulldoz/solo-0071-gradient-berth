const labels={waiting:'待发',leased:'领取中',done:'已提交',running:'运行中',paused:'已暂停',complete:'已完成',created:'建立运行',claimed:'领取分片',expired:'租期到期',submitted:'提交梯度',committed:'归约更新',saved:'保存制品',drain_requested:'请求节点排空',drain_resumed:'恢复节点调度',drain_ready:'排空收敛·可维护',drain_released:'排空截止释放'};
const drainStatus={draining:'排空中',ready:'可维护',resumed:'已恢复调度'};
const $=id=>document.getElementById(id);
function element(tag,text,cls){const el=document.createElement(tag);el.textContent=text;if(cls)el.className=cls;return el}
function table(where,heads,rows){const root=$(where);root.replaceChildren();if(!rows.length){root.append(element('p','暂无记录','muted'));return}const t=gridTable(heads,rows);root.append(t)}
function gridTable(heads,rows){const t=element('table','');const head=element('tr','');for(const h of heads)head.append(element('th',h));const thead=element('thead','');thead.append(head);t.append(thead);const body=element('tbody','');for(const row of rows){const line=element('tr','');for(const cell of row)line.append(element('td',String(cell??'—')));body.append(line)}t.append(body);return t}
function items(id,values,description,onClick,selected){const root=$(id);root.replaceChildren();if(!values.length)root.append(element('p','尚未登记','muted'));for(const value of values){const b=element('button',value.id,'list-item');b.append(element('small',description(value)));b.setAttribute('aria-current',String(value.id===selected));b.onclick=()=>onClick(value);root.append(b)}}
const fmt=n=>Number(n).toPrecision(5);
function activeDrainOf(state,nodeId){return (state.drains||[]).find(d=>d.node===nodeId&&(d.status==='draining'||d.status==='ready'))}
function renderDrains(root,state,resumeDrain){
  root.replaceChildren();
  const eps=state.drains||[];
  if(!eps.length){root.append(element('p','暂无排空安排。在右侧选择「请求节点排空」：请求后该节点停止领取新片，在途领取仍可在自身租期内提交；可指定最晚时钟强制释放。','muted'));return}
  const open=eps.filter(e=>e.status!=='resumed');
  const ready=eps.filter(e=>e.status==='ready').length;
  root.append(element('p',`共 ${eps.length} 个排空场次：${open.length-ready} 个排空中 · ${ready} 个已收敛可维护 · ${eps.length-open.length} 个已恢复调度`, 'muted drain-summary'));
  for(const ep of [...eps].reverse()){
    const card=element('div','','drain-card '+ep.status);
    const head=element('div','','drain-head');
    head.append(element('strong',`${ep.id} · 节点 ${ep.node}`));
    head.append(element('span',ep.status_label||drainStatus[ep.status]||ep.status,'drain-badge '+ep.status));
    card.append(head);
    const meta=[`请求于逻辑钟 ${ep.requested_at}`,
      ep.deadline!=null?`最晚截止 ${ep.deadline}`:'无硬性截止',
      ep.ready_at!=null?`收敛可维护于 ${ep.ready_at}`:null,
      ep.resumed_at!=null?`恢复调度于 ${ep.resumed_at}`:null,
      ep.note?`备注：${ep.note}`:null].filter(Boolean).join('　·　');
    card.append(element('div',meta,'muted drain-meta'));
    if(ep.blockers&&ep.blockers.length){
      card.append(element('div','当前阻塞（在途领取，可在自身期限内提交）','drain-sub'));
      card.append(gridTable(['运行','分片','尝试','租约截止','剩余时钟'],ep.blockers.map(b=>[b.run,b.shard,b.attempt,b.deadline,b.remaining])));
    }else if(ep.status==='draining'){
      card.append(element('p','当前无在途领取，正在收敛…','muted'));
    }else if(ep.status==='ready'){
      card.append(element('p',`✅ 已无阻塞：节点 ${ep.node} 自逻辑钟 ${ep.ready_at} 起可以维护。`,'drain-ready-text'));
    }
    if(ep.releases&&ep.releases.length){
      card.append(element('div','截止释放台账（其他节点可接手）','drain-sub'));
      card.append(gridTable(['运行','分片','旧尝试','租约截止','排空截止','释放时钟','原因'],
        ep.releases.map(r=>[r.run,r.shard,r.attempt,r.lease_deadline,r.drain_deadline,r.released_at,r.reason])));
    }
    if(ep.status==='draining'||ep.status==='ready'){
      const btn=element('button',ep.status==='ready'?'维护结束 · 恢复该节点接片':'取消排空 · 立即恢复接片','drain-resume-btn');
      btn.type='button';
      btn.onclick=()=>resumeDrain(ep.node,ep.id);
      card.append(btn);
    }
    root.append(card);
  }
}
export function render(state,selected,choose,selectArtifact,resumeDrain){
  $('clock').textContent='逻辑时钟 '+state.clock;
  $('run-count').textContent=state.runs.length;
  items('runs',state.runs,r=>labels[r.status]+' · 第 '+r.round+' 轮',r=>choose(r.id),selected);
  items('nodes',state.nodes,n=>{const ep=activeDrainOf(state,n.id);return '容量 '+n.capacity+' 行'+(ep?` · ${ep.status==='ready'?'可维护 '+ep.id:'排空中 '+ep.id+(ep.deadline!=null?' 截止'+ep.deadline:'')}`:'')},()=>{});
  items('artifacts',state.artifacts,a=>'完成 '+a.round+' 轮',a=>selectArtifact(a.id));
  renderDrains($('drains'),state,resumeDrain||(()=>{}));
  const run=state.runs.find(r=>r.id===selected);
  const root=$('detail');root.replaceChildren();
  if(run){
    root.append(element('h1',run.id+' · '+labels[run.status]));
    const metrics=element('div','','metrics');
    for(const [name,value] of [['完成轮次',run.completed+' / '+run.plan.rounds],['待发',run.counts.waiting||0],['领取中',run.counts.leased||0],['已提交',run.counts.done||0]]){
      const box=element('div','','metric');box.append(element('small',name),element('strong',value));metrics.append(box)}
    root.append(metrics);
    const rail=element('div','','rail');for(const s of run.shards)rail.append(element('span','',s.status));root.append(rail)
  }else root.append(element('h1','等待建立训练运行'),element('p','在右侧登记训练集与节点，再建立训练运行。','muted'));
  table('shards',['分片','样本数','状态','节点','尝试','截止'],(run?.shards||[]).map(s=>[s.id,s.rows.length,labels[s.status],s.lease?.node,s.attempt,s.lease?.deadline]));
  table('history',['轮次','样本数','更新前损失','更新后偏置'],(run?.history||[]).map(h=>[h.round,h.gradient.n,fmt(h.gradient.loss),fmt(h.model.bias)]));
  table('events',['序列','时钟','动作','分片','尝试'],state.events.filter(e=>!run||e.run===run.id||String(e.kind).startsWith('drain')).slice(-20).reverse().map(e=>[e.seq,e.clock,(labels[e.kind]||e.kind)+(e.drain?' · '+e.drain:''),e.shard,e.attempt]));
}
