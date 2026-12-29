"""条款映射工作台：一个单文件 HTML，客户双击就能改，不需要装东西、不需要懂 JSON。

为什么是单文件、无后端：
- 车厂和检测机构的内网通常不允许装工具、连外部服务，能给的只有一个 HTML；
- 条款映射本身是"人来定"的，工具的责任是把改错的代价降到零（即时校验、可回滚），
  不是把判断权收走。

页面能力：
1. 逐条编辑：编号、要求摘要、依据文件、挂哪些场景、挂哪些判定规则；
2. 矩阵视图：条款 × 场景 一屏看全，点格子就能挂/摘；
3. 即时校验：空场景、空规则、未知场景、场景无人覆盖，边改边报；
4. 导出：下载 clauses.json，回到 CLI 跑 `clause validate` 与 `sim-evidence run` 即可。
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, Optional

from . import clauses as clause_mod
from .scenario import Scenario

CSS = """
:root{--ink:#111827;--muted:#6b7280;--line:#e5e7eb;--soft:#f8fafc;--ok:#0f766e;--bad:#b91c1c;--warn:#b45309;--brand:#0f766e}
*{box-sizing:border-box}
body{margin:0;font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif;color:var(--ink);background:#fff;font-size:14px}
.top{display:flex;align-items:center;gap:16px;padding:16px 24px;border-bottom:1px solid var(--line);position:sticky;top:0;background:#fff;z-index:5}
.top h1{font-size:16px;margin:0;font-weight:600}
.top .stat{color:var(--muted);font-size:12.5px}
.top .spacer{flex:1}
button{font:inherit;border:1px solid var(--line);background:#fff;border-radius:7px;padding:7px 12px;cursor:pointer}
button:hover{border-color:#cbd5e1}
button.primary{background:var(--brand);color:#fff;border-color:var(--brand)}
button.ghost{color:var(--muted)}
.tabs{display:flex;gap:4px;padding:12px 24px 0}
.tab{padding:7px 14px;border-radius:8px 8px 0 0;cursor:pointer;color:var(--muted);font-size:13px}
.tab.on{background:var(--soft);color:var(--ink);font-weight:600;border:1px solid var(--line);border-bottom-color:var(--soft)}
.wrap{display:grid;grid-template-columns:236px 1fr;gap:0;border-top:1px solid var(--line);min-height:calc(100vh - 120px)}
.side{border-right:1px solid var(--line);padding:14px 10px;background:var(--soft)}
.side .item{padding:9px 10px;border-radius:7px;cursor:pointer;margin-bottom:2px}
.side .item:hover{background:#eef2f6}
.side .item.on{background:#fff;border:1px solid var(--line)}
.side .cid{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--brand)}
.side .ct{font-size:12px;color:var(--muted);overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.main{padding:18px 24px 40px;max-width:980px}
.field{margin-bottom:14px}
.field label{display:block;font-size:12px;color:var(--muted);margin-bottom:5px}
input[type=text],textarea{width:100%;font:inherit;padding:9px 11px;border:1px solid var(--line);border-radius:7px}
input:focus,textarea:focus{outline:none;border-color:#94a3b8}
.chips{display:flex;flex-wrap:wrap;gap:6px}
.chip{border:1px solid var(--line);border-radius:999px;padding:5px 11px;font-size:12.5px;cursor:pointer;background:#fff;color:#374151}
.chip.on{background:#ecfdf5;border-color:#6ee7b7;color:#065f46}
.chip small{color:var(--muted);margin-left:6px}
.panel{border:1px solid var(--line);border-radius:9px;padding:12px 14px;margin-top:18px}
.panel h3{margin:0 0 8px;font-size:13px}
.issue{font-size:12.5px;padding:4px 0;border-bottom:1px dashed #f1f5f9}
.issue.err{color:var(--bad)}
.issue.warn{color:var(--warn)}
.issue.ok{color:var(--ok)}
.scroll{overflow-x:auto}
.matrix{border-collapse:collapse;font-size:12.5px;table-layout:fixed}
.matrix th,.matrix td{border:1px solid var(--line);padding:6px 4px;text-align:center}
.matrix th{height:132px;vertical-align:bottom}
.matrix th .v{writing-mode:vertical-rl;text-orientation:mixed;margin:0 auto;font-weight:500;letter-spacing:.2px}
.matrix th .rot{font-size:10.5px;margin-top:4px}
.matrix th.side-h{vertical-align:bottom;text-align:left;font-weight:500}
.matrix td.side-h{text-align:left;padding:7px 8px}
.matrix td.side-h .ct{font-size:11.5px;color:var(--muted);white-space:nowrap;overflow:hidden;text-overflow:ellipsis;max-width:170px}
.matrix td.cell{cursor:pointer;user-select:none}
.matrix td.cell.on{background:#ecfdf5;color:#065f46;font-weight:600}
.matrix td.cell:hover{background:#f1f5f9}
.matrix td.cell.on:hover{background:#d1fae5}
.matrix .cid{font-family:ui-monospace,Menlo,monospace;font-size:11.5px;color:var(--brand);white-space:nowrap}
.matrix .rot{font-size:11px;color:var(--muted)}
.matrix td.total,.matrix th.total{background:var(--soft);font-weight:600}
.hint{color:var(--muted);font-size:12px;margin:8px 0 0}
.toast{position:fixed;right:20px;bottom:20px;background:#111827;color:#fff;padding:10px 14px;border-radius:8px;font-size:13px;opacity:0;transition:.2s}
.toast.on{opacity:1}
.hidden{display:none}
"""

JS = r"""
const DATA = __DATA__;
let book = JSON.parse(JSON.stringify(DATA.book));
let cur = (book.clauses[0]||{}).id || null;
const SC = DATA.scenarios, RULES = DATA.rules;

const el = (h) => { const d=document.createElement('div'); d.innerHTML=h.trim(); return d.firstChild; };
const esc = (s)=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));

function clauseById(id){ return book.clauses.find(c=>c.id===id); }

function validate(){
  const out=[]; const covered=new Set(); const ids={};
  book.clauses.forEach(c=>{
    ids[c.id]=(ids[c.id]||0)+1;
    if(!/^[A-Z][A-Z0-9]{1,9}-[0-9]{2}$/.test(c.id)) out.push({lv:'err',t:`${c.id}：编号不符合“大写前缀-两位数字”`});
    if(!c.title || !c.title.trim()) out.push({lv:'err',t:`${c.id}：要求摘要为空`});
    if(!c.scenarios.length) out.push({lv:'err',t:`${c.id}：没有挂场景，覆盖矩阵里会永远是未覆盖`});
    c.scenarios.forEach(s=>{ if(!SC.find(x=>x.id===s)) out.push({lv:'err',t:`${c.id}：引用了不存在的场景 ${s}`}); else covered.add(s); });
    if(!c.rules.length) out.push({lv:'err',t:`${c.id}：没有挂判定规则`});
    c.rules.forEach(r=>{ if(!RULES.includes(r)) out.push({lv:'err',t:`${c.id}：引用了不存在的规则 ${r}`}); });
  });
  Object.entries(ids).forEach(([k,n])=>{ if(n>1) out.push({lv:'err',t:`${k}：编号重复 ${n} 次`}); });
  SC.forEach(s=>{ if(!covered.has(s.id)) out.push({lv:'warn',t:`场景 ${s.id} 没有对应任何条款：它跑了，但不进入任何覆盖结论`}); });
  return out;
}

function renderSide(){
  const side=document.getElementById('side');
  side.innerHTML='';
  book.clauses.forEach(c=>{
    const d=el(`<div class="item ${c.id===cur?'on':''}"><div class="cid">${esc(c.id)}</div><div class="ct">${esc(c.title||'（未填写）')}</div></div>`);
    d.onclick=()=>{ cur=c.id; renderAll(); };
    side.appendChild(d);
  });
  const add=el(`<div class="item" style="color:#0f766e">＋ 新增条款</div>`);
  add.onclick=()=>{
    const id=prompt('条款编号，如 LANE-01'); if(!id) return;
    if(clauseById(id)){ alert('编号已存在'); return; }
    book.clauses.push({id,title:'',std:'',scenarios:[],rules:['R1_no_contact']});
    cur=id; renderAll();
if(new URLSearchParams(location.search).get('tab')==='matrix') switchTab('matrix');
  };
  side.appendChild(add);
}

function renderEditor(){
  const c=clauseById(cur);
  const box=document.getElementById('editor');
  if(!c){ box.innerHTML='<p class="hint">左侧选择或新增一条条款。</p>'; return; }
  box.innerHTML=`
    <div class="field"><label>条款编号（引用键，改动会影响历史报告对比）</label>
      <input type="text" id="f-id" value="${esc(c.id)}"></div>
    <div class="field"><label>要求摘要（写“系统应当做到什么”，别写测试步骤）</label>
      <textarea id="f-title" rows="2">${esc(c.title)}</textarea></div>
    <div class="field"><label>依据文件（标准号 / 客户规范条目）</label>
      <input type="text" id="f-std" value="${esc(c.std)}"></div>
    <div class="field"><label>覆盖场景 <span class="hint">（挂了场景才会进入覆盖矩阵）</span></label>
      <div class="chips" id="f-sc">${SC.map(s=>`<span class="chip ${c.scenarios.includes(s.id)?'on':''}" data-id="${s.id}">${esc(s.id)}<small>${esc(s.name)}</small></span>`).join('')}</div></div>
    <div class="field"><label>判定规则 <span class="hint">（决定这条用例“过”还是“不过”）</span></label>
      <div class="chips" id="f-rules">${RULES.map(r=>`<span class="chip ${c.rules.includes(r)?'on':''}" data-id="${r}">${esc(r)}</span>`).join('')}</div></div>
    <div class="field"><label>备注（可写判定口径、争议点、待客户确认项）</label>
      <textarea id="f-note" rows="2">${esc(c.note||'')}</textarea></div>
    <button class="ghost" id="f-del">删除这条条款</button>`;

  const bind=(sel,list,key)=>{
    box.querySelectorAll(sel+' .chip').forEach(ch=>{
      ch.onclick=()=>{
        const id=ch.dataset.id;
        const i=c[key].indexOf(id);
        if(i>=0) c[key].splice(i,1); else c[key].push(id);
        ch.classList.toggle('on');
        renderIssues(); renderMatrix(); renderStats();
      };
    });
  };
  bind('#f-sc',SC,'scenarios'); bind('#f-rules',RULES,'rules');

  box.querySelector('#f-id').onchange=(e)=>{
    const nv=e.target.value.trim();
    if(nv&&!clauseById(nv)){ const old=c.id; c.id=nv; cur=nv; renderAll(); }
    else { e.target.value=c.id; }
  };
  box.querySelector('#f-title').oninput=(e)=>{ c.title=e.target.value; renderSide(); renderIssues(); };
  box.querySelector('#f-std').oninput=(e)=>{ c.std=e.target.value; };
  box.querySelector('#f-note').oninput=(e)=>{ c.note=e.target.value; };
  box.querySelector('#f-del').onclick=()=>{
    if(!confirm(`删除 ${c.id}？`)) return;
    book.clauses=book.clauses.filter(x=>x.id!==c.id);
    cur=book.clauses.length?book.clauses[0].id:null; renderAll();
  };
}

function renderIssues(){
  const list=validate(); const errs=list.filter(x=>x.lv==='err').length;
  const html = (list.length? list.map(i=>`<div class="issue ${i.lv}">${i.lv==='err'?'✗':'!'} ${esc(i.t)}</div>`).join('')
    : '<div class="issue ok">✓ 校验通过：条款、场景、规则之间没有断链</div>');
  ['issues','issues2'].forEach(id=>{ const b=document.getElementById(id); if(b) b.innerHTML=html; });
  const badge=document.getElementById('badge');
  if(badge){ badge.textContent = errs? `${errs} 个错误` : '校验通过'; badge.style.color = errs? 'var(--bad)':'var(--ok)'; }
}

function renderMatrix(){
  const box=document.getElementById('matrix'); if(!box) return;
  const head=`<tr><th class="side-h">条款 \ 场景</th>${SC.map(s=>{
    const cov=s.coverage&&s.coverage.total?`${s.coverage.passed}/${s.coverage.total}`:'未跑';
    return `<th><div class="v">${esc(s.id)}</div><div class="rot">${esc(cov)}</div></th>`;
  }).join('')}<th class="total">合计</th></tr>`;
  const rows=book.clauses.map(c=>{
    const cells=SC.map(s=>`<td class="cell ${c.scenarios.includes(s.id)?'on':''}" data-c="${esc(c.id)}" data-s="${esc(s.id)}">${c.scenarios.includes(s.id)?'●':''}</td>`).join('');
    return `<tr><td class="side-h"><span class="cid">${esc(c.id)}</span><div class="ct">${esc(c.title||'（未填写）')}</div></td>${cells}<td class="total">${c.scenarios.length}</td></tr>`;
  }).join('');
  const colTotals=SC.map(s=>`<td class="total">${book.clauses.filter(c=>c.scenarios.includes(s.id)).length}</td>`).join('');
  const cols=`<colgroup><col style="width:186px">${SC.map(()=>'<col style="width:74px">').join('')}<col style="width:56px"></colgroup>`;
  box.innerHTML=`<div class="scroll"><table class="matrix">${cols}<thead>${head}</thead><tbody>${rows}<tr><td class="side-h rot">覆盖条款数</td>${colTotals}<td class="total">${book.clauses.length}</td></tr></tbody></table></div>`;
  box.querySelectorAll('td.cell').forEach(td=>{
    td.onclick=()=>{
      const c=clauseById(td.dataset.c); const s=td.dataset.s;
      const i=c.scenarios.indexOf(s);
      if(i>=0) c.scenarios.splice(i,1); else c.scenarios.push(s);
      renderMatrix(); renderEditor(); renderIssues();
    };
  });
}

function renderStats(){
  const total=book.clauses.length;
  const sc=new Set(); book.clauses.forEach(c=>c.scenarios.forEach(s=>sc.add(s)));
  const st=document.getElementById('stats');
  if(st) st.textContent=`${total} 条条款 · 覆盖 ${sc.size}/${SC.length} 个场景 · ${RULES.length} 条规则`;
}

function renderAll(){ renderSide(); renderEditor(); renderMatrix(); renderIssues(); renderStats(); }

function download(){
  const out={note:book.note||'',clauses:book.clauses};
  const blob=new Blob([JSON.stringify(out,null,2)+'\n'],{type:'application/json'});
  const a=document.createElement('a');
  a.href=URL.createObjectURL(blob); a.download='clauses.json'; a.click();
  toast('已导出 clauses.json，放回 rules/ 后跑 clause validate');
}
function copyJSON(){
  navigator.clipboard.writeText(JSON.stringify({note:book.note||'',clauses:book.clauses},null,2));
  toast('已复制到剪贴板');
}
function toast(msg){ const t=document.getElementById('toast'); t.textContent=msg; t.classList.add('on'); setTimeout(()=>t.classList.remove('on'),2200); }

document.getElementById('btn-dl').onclick=download;
document.getElementById('btn-copy').onclick=copyJSON;
document.getElementById('tab-edit').onclick=()=>switchTab('edit');
document.getElementById('tab-matrix').onclick=()=>switchTab('matrix');
function switchTab(name){
  document.getElementById('tab-edit').classList.toggle('on',name==='edit');
  document.getElementById('tab-matrix').classList.toggle('on',name==='matrix');
  document.getElementById('pane-edit').classList.toggle('hidden',name!=='edit');
  document.getElementById('pane-matrix').classList.toggle('hidden',name!=='matrix');
}
renderAll();
const _tab=new URLSearchParams(location.search).get('tab');
if(_tab==='matrix') switchTab('matrix');
"""


def _coverage_from_run(run_dir: Optional[Path]) -> Dict[str, Dict[str, Any]]:
    if not run_dir:
        return {}
    summary = run_dir / "summary.json"
    if not summary.exists():
        return {}
    try:
        data = json.loads(summary.read_text(encoding="utf-8"))
        return {k: {"total": v.get("total", 0), "passed": v.get("passed", 0)}
                for k, v in (data.get("by_scenario") or {}).items()}
    except Exception:
        return {}


def build_workbench(doc: Dict[str, Any], lib: Dict[str, Scenario], run_dir: Optional[Path] = None,
                    out_path: str | Path = "output/clause_workbench.html") -> Path:
    coverage = _coverage_from_run(run_dir)
    data = {
        "book": {"note": doc.get("note", ""), "clauses": [c.to_dict() for c in clause_mod.clauses_of(doc)]},
        "scenarios": [
            {"id": s.id, "name": s.name, "tags": list(s.tags),
             "coverage": coverage.get(s.id, {})}
            for s in sorted(lib.values(), key=lambda x: x.id)
        ],
        "rules": list(clause_mod.RULE_IDS),
        "coverage": coverage,
    }
    html = f"""<!doctype html>
<html lang="zh-CN"><head><meta charset="utf-8"><title>条款映射工作台 · sim-evidence</title>
<style>{CSS}</style></head><body>
<div class="top">
  <h1>条款映射工作台</h1>
  <span class="stat" id="stats"></span>
  <span class="stat" id="badge"></span>
  <span class="spacer"></span>
  <button class="ghost" id="btn-copy">复制 JSON</button>
  <button class="primary" id="btn-dl">导出 clauses.json</button>
</div>
<div class="tabs">
  <div class="tab on" id="tab-edit">逐条编辑</div>
  <div class="tab" id="tab-matrix">覆盖矩阵</div>
</div>
<div class="wrap">
  <div class="side" id="side"></div>
  <div class="main">
    <div id="pane-edit">
      <div id="editor"></div>
      <div class="panel"><h3>校验</h3><div id="issues"></div></div>
    </div>
    <div id="pane-matrix" class="hidden">
      <p class="hint">点格子即可给条款挂上/摘掉场景。挂上≠通过，通过率要在 <code>sim-evidence run</code> 之后看报告。</p>
      <div id="matrix"></div>
      <div class="panel"><h3>校验</h3><div id="issues2"></div></div>
    </div>
  </div>
</div>
<div class="toast" id="toast"></div>
<script>{JS.replace("__DATA__", json.dumps(data, ensure_ascii=False))}</script>
</body></html>"""
    p = Path(out_path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(html, encoding="utf-8")
    return p
