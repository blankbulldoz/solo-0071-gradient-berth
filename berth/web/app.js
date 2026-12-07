import {request} from './api.js';import {actions,setupSelect,drawForm,readForm} from './forms.js';import {render} from './view.js';
const $=id=>document.getElementById(id);let state={runs:[],nodes:[],datasets:[],artifacts:[],events:[]},selected=null;
let contractDraft=null;
function redraw(){render(state,selected,id=>{selected=id;redraw()},id=>{$('action').value='evaluate';refreshFields();$('field-artifact').value=id});refreshFields()}
function applyContractDraft(){
  if($('action').value!=='warmstart'||!contractDraft)return;
  const set=(id,value)=>{const el=$(id);if(el&&value!==undefined&&value!==null)el.value=value;};
  set('field-artifact',contractDraft.artifact);
  set('field-dataset',contractDraft.dataset);
  const rel=$('field-relations');if(rel&&contractDraft.relations)rel.value=JSON.stringify(contractDraft.relations,null,2);
  const tol=$('field-tolerance');if(tol)tol.value=contractDraft.tolerance==null?'':contractDraft.tolerance;
  set('field-cap_metric',contractDraft.cap_metric||'mse');
  if(contractDraft.recommended){const map={exact:'exact',drop:'drop',fit_train:'fit',reject:'reject',plan:'plan'};set('field-decision',map[contractDraft.recommended]||'exact');}
}
function refreshFields(){
  drawForm($('fields'),$('action').value,state,selected);
  applyContractDraft();
  const runField=$('field-run');
  const shardField=$('field-shard');
  if (runField) runField.onchange=()=>{selected=runField.value;redraw()};
  if (shardField) {
    const syncLease=()=>{
      const shard=state.runs.find(run=>r.id===selected)?.shards.find(s=>s.id===shardField.value);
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
setupSelect($('action'));$('action').onchange=refreshFields;$('refresh').onclick=refresh;$('operation').onsubmit=async e=>{e.preventDefault();const action=$('action').value;const body=readForm(e.currentTarget);try{const data=await request(action,body);$('response').textContent=JSON.stringify(data,null,2);if(action==='run'||action==='restore')selected=data.id;
  if(action==='contract_plan')contractDraft={...body,recommended:data.decision_guide?.recommended};
  if(action==='warmstart')contractDraft={...body};
  await refresh();
  if(action==='contract_plan'){const c=data.coverage;message(c.complete?'分析完成：契约覆盖全部旧特征，可精确保持；推荐 decision=exact':('分析完成：不可确定旧贡献 '+c.missing.map(m=>m.old).join('、')+'；候选与上限见结果，推荐 '+data.decision_guide?.recommended+'（切到「执行决策」可带出本表单）'));}
  else if(action==='warmstart'){message(data.decision==='rejected'?'已记录拒绝，未生成新制品；旧制品仍可推理':('跨契约新制品已生成并绑定新数据：'+data.artifact.id.slice(0,12)+(data.idempotent?'（内容幂等命中）':'')));}
  else{message(actions[action][0]+'成功');}
}catch(e){message(e.message,true)}};refresh();
