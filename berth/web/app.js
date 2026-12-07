import {request} from './api.js';import {actions,setupSelect,drawForm,readForm} from './forms.js';import {render} from './view.js';
const $=id=>document.getElementById(id);let state={runs:[],nodes:[],datasets:[],artifacts:[],drains:[],events:[]},selected=null;
function redraw(){render(state,selected,id=>{selected=id;redraw()},id=>{$('action').value='evaluate';refreshFields();$('field-artifact').value=id},resumeDrain);refreshFields()}
function refreshFields(){
  drawForm($('fields'),$('action').value,state,selected);
  const runField=$('field-run');
  const shardField=$('field-shard');
  if (runField) runField.onchange=()=>{selected=runField.value;redraw()};
  if (shardField) {
    const syncLease=()=>{
      const shard=state.runs.find(run=>run.id===selected)?.shards.find(s=>s.id===shardField.value);
      if (shard?.lease) {
        $('field-node').value=shard.lease.node;
        $('field-attempt').value=shard.lease.attempt;
      }
    };
    shardField.onchange=syncLease;
    syncLease();
  }
}
function message(text,error=false){$('feedback').textContent=text;$('feedback').className=error?'error':''}
async function refresh(){try{state=await request('overview');if(!state.runs.some(r=>r.id===selected))selected=state.runs.at(-1)?.id;redraw();message('状态已同步')}catch(e){message(e.message,true)}}
async function resumeDrain(node,drainId){
  try{
    const data=await request('drain_resume',{node});
    $('response').textContent=JSON.stringify(data,null,2);
    await refresh();
    message(drainId?`${drainId} 已恢复：节点 ${node} 重新接受领取`:`节点 ${node} 已恢复调度`);
  }catch(e){message(e.message,true)}
}
setupSelect($('action'));$('action').onchange=refreshFields;$('refresh').onclick=refresh;$('operation').onsubmit=async e=>{e.preventDefault();const action=$('action').value;try{const data=await request(action,readForm(e.currentTarget));$('response').textContent=JSON.stringify(data,null,2);if(action==='run'||action==='restore')selected=data.id;await refresh();message(actions[action][0]+'成功')}catch(e){message(e.message,true)}};refresh();
