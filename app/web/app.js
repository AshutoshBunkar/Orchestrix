const $ = s => document.querySelector(s)
const main = $('main')
const paths = {
 send:'M12 20V4m-7 7 7-7 7 7',
 dashboard:'M3 3h7v7H3z M14 3h7v7h-7z M3 14h7v7H3z M14 14h7v7h-7z',
 studio:'M21 14a4 4 0 0 1-4 4H9l-6 4V7a4 4 0 0 1 4-4h10a4 4 0 0 1 4 4z M8 9h8M8 13h4',
 compare:'M4 20V10h4v10z M10 20V4h4v16z M16 20V8h4v12z',
 retry:'M3 11a9 9 0 1 1 2 7M3 4v7h7 M12 7v5l4 2',
 models:'m2 7 10-5 10 5-10 5z M2 12l10 5 10-5 M2 17l10 5 10-5',
 settings:'M3 6h4m4 0h10M3 18h10m4 0h4M7 4h4v4H7zM13 16h4v4h-4z',
 menu:'M3 6h18M3 12h18M3 18h18',
 moon:'M21 14A9 9 0 0 1 10 3a9 9 0 1 0 11 11Z',
 sun:'M17 12a5 5 0 1 1-10 0 5 5 0 1 1 10 0 M12 2v2m0 16v2M2 12h2m16 0h2M5 5l1 1m12 12 1 1M5 19l1-1M18 6l1-1',
 plus:'M12 4v16M4 12h16',
 cost:'M12 2v20M18 6H9a3 3 0 0 0 0 6h6a3 3 0 0 1 0 6H6',
 quality:'m12 2 9 4v6q-1 6-9 10-8-4-9-10V6z M8 12l3 3 5-6',
 activity:'M2 12h5l3-9 4 18 3-9h5',
 log:'M5 3h14v18H5z M9 8h6M9 12h6M9 16h4'
}
const icon = k => `<svg aria-hidden="true" width="19" height="19" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="${paths[k]}"/></svg>`
const esc = v => String(v ?? '').replaceAll('&','&amp;').replaceAll('<','&lt;').replaceAll('>','&gt;').replaceAll('"','&quot;')
const pages = {dashboard:'Dashboard',studio:'Ask Orchestrix',compare:'Model comparison',retry:'Retry inspector',models:'Model directory',log:'Benchmark log',settings:'Settings'}
const strategies = {balanced:'Balanced',best_quality:'Best quality',cost_optimized:'Cost optimized',instruction_focused:'Instruction focused'}
const pretty = s => s.replaceAll('_',' ').replace(/\b\w/g,c=>c.toUpperCase()).replace('Gpt ','GPT-').replace('Llama 2 ','Llama 2 ').replace('Ultralm','UltraLM').replace('Wizardlm','WizardLM')
const options = (obj,value) => Object.entries(obj).map(([k,v])=>`<option value="${esc(k)}" ${value===k?'selected':''}>${esc(v)}</option>`).join('')
const nav = k => `<a href="#${k}">${icon(k)}${pages[k]}</a>`
$('nav').innerHTML='<small>Workspace</small>'+['studio','dashboard','compare','retry'].map(nav).join('')+'<small>Resources</small>'+nav('models')+nav('log')
$('#settings').insertAdjacentHTML('afterbegin',icon('settings'))
const mobile = matchMedia('(max-width:1050px)')
function syncMenu(){
 const visible=mobile.matches?document.body.classList.contains('open'):!document.body.classList.contains('collapsed')
 $('#menu').setAttribute('aria-expanded',String(visible))
}
function menu(){
 document.body.classList.toggle(mobile.matches?'open':'collapsed')
 syncMenu()
}
$('#menu').innerHTML=icon('menu')
$('#menu').onclick=menu
$('#shade').onclick=menu
function closeMenu(){document.body.classList.remove('open');syncMenu()}
mobile.onchange=()=>{document.body.classList.remove('open','collapsed');syncMenu()}
onkeydown=e=>{if(e.key==='Escape')closeMenu()}
function theme(dark){
 document.documentElement.classList.toggle('dark',dark)
 $('#theme').innerHTML=icon(dark?'sun':'moon')
 $('#theme').ariaLabel=$('#theme').title=dark?'Switch to light mode':'Switch to dark mode'
 localStorage.theme=dark?'dark':'light'
}
theme(localStorage.theme==='dark')
$('#theme').onclick=()=>theme(localStorage.theme!=='dark')
const hosted=location.protocol==='https:' || (location.protocol==='http:' && location.port!=='8510')
let api=hosted?location.origin:(localStorage.api || 'http://127.0.0.1:8000'), strategy='balanced', data, rows=[], models={}, page, limit=0
const prefs={temperature:0.7,max_tokens:hosted?512:1024,use_cache:true}
function modal(title,body){
 $('article').innerHTML='<h2>'+esc(title)+'</h2>'+body
 $('dialog').showModal()
}
async function request(path,payload){
 const r=await fetch(api+'/api/v1/'+path,{signal:AbortSignal.timeout(payload?150000:4000),...(payload?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(payload)}:{})})
 if(!r.ok){
  const detail=(await r.json().catch(()=>({}))).detail
  throw Error('HTTP '+r.status+' — '+(Array.isArray(detail)?detail.map(x=>x.msg).join(', '):detail||'Request failed'))
 }
 return r.json()
}
let liveTargets={}
function targetOptions(value=''){
 return options({'':'Automatic routing',...liveTargets},value)
}
async function health(){
 const btn=$('#health')
 try{
  const h=await request('health')
  liveTargets=h.generation_targets||{}
  const override=$('#override')
  if(override){
   const selected=override.value
   override.innerHTML=targetOptions(selected)
   if(selected && !(selected in liveTargets))override.add(new Option(selected+' (unavailable)',selected,true,true))
  }
  btn.textContent='API connected'
  btn.className='ok'
  btn.onclick=()=>modal('System status',`<p>${esc(h.evaluator_models_loaded)} evaluator models loaded</p><p>Vector cache: ${h.vector_cache_active?'Active':'Inactive'}</p><p>Models: ${esc(Object.values(h.generation_targets||{}).join(', ')||'None')}</p>`)
 }catch{
  liveTargets={}
  btn.textContent='API offline'
  btn.className=''
  btn.onclick=()=>location.hash='settings'
 }
}
const colors=['#129779','#ed8741','#6589c6','#b89149']
const strategySelect=()=>`<select aria-label="Routing strategy" id="strategy">${options(strategies,strategy)}</select>`
const heading=(desc,tools='')=>`<div class="flex between heading"><div><div class="eyebrow">${page==="dashboard"?"Saved benchmark  /  "+esc(data.timestamp.slice(0,10)):"Workspace  /  "+String(Object.keys(pages).indexOf(page)+1).padStart(2,"0")}</div><h1>${page==="dashboard"?"Routing overview":pages[page]}</h1><p>${desc}</p></div><div class="flex">${tools}</div></div>`
const table=(heads,body)=>`<div class="scroll"><table><thead><tr><th>#</th>${heads.map(x=>'<th>'+esc(x)+'</th>').join('')}</tr></thead><tbody>${body.map((r,i)=>'<tr><td class="index">'+String(i+1).padStart(2,'0')+'</td>'+r.map(x=>'<td>'+x+'</td>').join('')+'</tr>').join('')}</tbody></table></div>`
const mean=a=>a.reduce((s,x)=>s+x,0)/a.length
const chosen=r=>r.strategies[strategy]
function groups(f){
 const result=[]
 for(let i=0;i<rows.length;i+=4)result.push(mean(rows.slice(i,i+4).map(f)))
 return result
}
function curve(points){
 return points.map(([x,y],i)=>{
  if(!i)return 'M'+x+' '+y
  const [px,py]=points[i-1], mid=(px+x)/2
  return `C${mid} ${py} ${mid} ${y} ${x} ${y}`
 }).join(' ')
}
function series(id,color,points,bottom){
 const d=curve(points)
 return `<defs><linearGradient id="${id}" x2="0" y2="1"><stop stop-color="${color}" stop-opacity=".24"/><stop offset="1" stop-color="${color}" stop-opacity=".01"/></linearGradient></defs><path fill="url(#${id})" d="${d}V${bottom}H${points[0][0]}Z"/><path fill="none" stroke="${color}" stroke-width="2.5" d="${d}"/>`
}
function card(i,key,name,value,caption,values){
 const min=Math.min(...values), range=Math.max(...values)-min||1
 const points=values.map((v,j)=>[j*96/(values.length-1)+2,31-27*(v-min)/range])
 return `<section style="--c:${colors[i]}"><div class="flex"><span class="badge">${icon(key)}</span>${name}</div><div class="value">${value}</div><small>${caption}</small><svg aria-hidden="true" class="spark" viewBox="0 0 100 38">${series(key,colors[i],points,38)}</svg></section>`
}
const metrics={
 quality:['Quality',r=>chosen(r).overall_quality,r=>r.baselines.gpt_4.overall],
 cost:['Cost factor',r=>chosen(r).cost_factor,r=>r.baselines.gpt_4.cost]
}
let metric='quality'
function plot(){
 const svg=$('.plot')
 if(!svg)return
 const width=svg.clientWidth, end=width-15
 const [label,a,b]=metrics[metric], A=groups(a),B=groups(b)
 const min=metric==='cost'?0:Math.floor(Math.min(...A,...B)*2)/2
 const max=metric==='cost'?1:Math.ceil(Math.max(...A,...B)*2)/2
 const x=i=>36+i*(end-36)/(A.length-1), y=v=>190-(v-min)*172/(max-min||1)
 svg.innerHTML=Array.from({length:5},(_,i)=>{
  const v=min+(max-min)*i/4
  return `<text x="0" y="${y(v)+4}">${v.toFixed(2)}</text><path d="M36 ${y(v)}H${end}" stroke="var(--line)" stroke-dasharray="4 4"/>`
 }).join('')+[B,A].map((v,j)=>series('line'+j,colors[1-j],v.map((n,i)=>[x(i),y(n)]),190)).join('')+
 A.map((v,i)=>`<circle cx="${x(i)}" cy="${y(v)}" r="3.4" fill="${colors[0]}" stroke="var(--paper)" stroke-width="1.5"/>${i%(width<450?5:3)?'':`<text text-anchor="middle" x="${x(i)}" y="213">${(i+1)*4}</text>`}<rect x="${x(i)-(end-36)/30}" y="0" height="200" width="${(end-36)/15}" fill="transparent"><title>Queries ${4*i+1}–${4*i+4} · ${label} · Router ${v.toFixed(3)} · GPT-4 ${B[i].toFixed(3)}</title></rect>`).join('')
}
new ResizeObserver(plot).observe(main)
const usd = n => n == null ? 'Unknown' : '$'+Number(n).toFixed(8)
function usagePanel(m){
 const pct=m.hit_rate==null?'—':(100*m.hit_rate).toFixed(1)+'%'
 const duration=g=>[g.p50_ms,g.p95_ms,g.p99_ms].map(n=>n==null?'—':Number(n).toFixed(1)).join(' / ')
 const facts=[['Requests',m.requests],['Failures',m.failures],['Provider calls',m.provider_calls],
  ['Judge calls',m.judge_calls],['Cache hit rate',pct],[m.unpriced_calls?'Known subtotal':'Est. token cost',usd(m.known_usd)],
  ['Est. avoided',usd(m.avoided_usd)],['Unpriced calls',m.unpriced_calls]]
 const totals=Object.entries(m.by_model).map(([name,v])=>[esc(name),esc(v.calls),esc(v.input_tokens??'Unknown'),esc(v.output_tokens??'Unknown'),usd(v.known_usd)+(v.unpriced_calls?' (partial)':''),duration(v)])
 return '<dl>'+facts.map(([key,v])=>'<div><dt>'+key+'</dt><dd>'+esc(v)+'</dd></div>').join('')+'</dl>'+
  '<p>Request latency in ms (p50 / p95 / p99) · Fresh '+duration(m.fresh)+' · Cached '+duration(m.cached)+'</p>'+
  (totals.length?table(['Provider / model','Calls','Input tokens','Output tokens','Est. USD','Call ms (p50 / p95 / p99)'],totals):'')+
  '<small>Last '+esc(m.window)+' requests in this API process. Standard rates as of '+esc(m.price_date)+'. Estimates exclude account credits and discounts.</small>'
}
async function refreshUsage(){
 const panel=$('#usage-panel'), button=$('#usage-refresh')
 button.disabled=true
 try{
  const m=await request('metrics')
  panel.innerHTML=m.requests?usagePanel(m):'<p>No requests yet. Generate an answer in Ask Orchestrix to see usage here.</p>'
 }catch{
  panel.textContent='Live metrics unavailable. Connect the API in Settings and refresh.'
 }finally{button.disabled=false}
}
function dashboard(){
 const s=data.global_summary[strategy]
 const tiers=Object.entries(s.tier_distribution)
 const counts=Object.entries(s.model_counts).sort((a,b)=>b[1]-a[1])
 main.innerHTML=heading('MT-Bench and MMLU predictions compared with GPT-4.',strategySelect()+'<a class="primary" style="padding:10px 16px;border-radius:9px" href="#studio">'+icon('plus')+' New prompt</a>')+
 '<div class="grid">'+card(0,'activity','Queries scored',rows.length,'Across two datasets',groups(r=>1).map((_,i)=>4*i+4))+
 card(1,'cost','Predicted cost reduction',s.cost_reduction_pct+'%','vs. GPT-4 estimate',groups(r=>1-chosen(r).cost_factor))+
 card(2,'quality','Quality retained',s.quality_retention_pct+'%','vs. GPT-4 score',groups(r=>chosen(r).overall_quality/r.baselines.gpt_4.overall))+
 card(3,'models','Avg. tokens',s.avg_tokens,'Predicted per query',groups(r=>chosen(r).predicted_tokens))+
 `</div><div class="charts"><section><div class="flex between"><h2>Score comparison</h2><select aria-label="Chart metric" id="metric">${options({quality:'Quality',cost:'Cost factor'},metric)}</select></div>
 <div class="legend"><span><i class="dot" style="--c:${colors[0]}"></i>${strategies[strategy]}</span><span><i class="dot" style="--c:${colors[1]}"></i>GPT-4 baseline</span></div>
 <svg class="plot" role="img" aria-label="Router and GPT-4 predictions averaged over groups of four queries"></svg><small>Query number · Mean of four prompts per point</small></section>
 <section class="mix"><h2>Routing by tier</h2><div class="segments">${tiers.map(([k,n],i)=>`<span style="background:${colors[i]};flex:${n}" title="${esc(k)}: ${n}"></span>`).join('')}</div>
 ${tiers.map(([k,n],i)=>`<div class="tier"><i class="dot" style="--c:${colors[i]}"></i>${esc(k)}<b>${n}</b><small>${(100*n/rows.length).toFixed(1)}%</small></div>`).join('')}
 <div class="eyebrow">Most selected models</div>
 ${counts.slice(0,3).map(([name,n],i)=>`<div class="rank"><span class="index">0${i+1}</span>${esc(pretty(name))}<b>${n}</b></div>`).join('')}</section></div>
 <section id="live"><div class="flex between"><h2>Live API usage</h2><button id="usage-refresh">Refresh</button></div>
   <div id="usage-panel" aria-live="polite">Checking usage…</div></section>
   <section><div class="flex between"><h2>Benchmark queries</h2><a class="link" href="#log">View all →</a></div><p>Saved ${esc(data.timestamp.slice(0,10))} · Predicted scores and costs</p><div id="list"></div></section>`
 $('#metric').onchange=e=>{metric=e.target.value;plot()}
 plot()
 listing(rows.slice(0,5))
 main.querySelector('.heading').after($('#live'))
 $('#usage-refresh').onclick=refreshUsage
 refreshUsage()
}
function listing(items){
 $('#list').innerHTML=items.length?table(['Prompt','Dataset','Selected model','Quality','Cost factor','Details'],items.map(r=>{
  const m=chosen(r)
  return [esc(r.prompt),esc(r.benchmark),'<span class="tag">'+esc(pretty(m.selected_model))+'</span>',m.overall_quality.toFixed(2),m.cost_factor.toFixed(2),`<button data-row="${rows.indexOf(r)}">Inspect</button>`]
 })):'<p>No matching queries.</p>'
 $('#list').onclick=e=>{
  const r=rows[e.target.dataset.row]
  if(r)modal(r.benchmark+' · '+r.category,'<pre>'+esc(r.prompt)+'</pre>'+table(['Strategy','Model','Quality','Cost factor'],Object.entries(r.strategies).map(([k,v])=>[strategies[k],esc(pretty(v.selected_model)),v.overall_quality,v.cost_factor])))
 }
}
function logPage(){
 main.innerHTML=heading('Search saved prompts and inspect all four routing decisions.',strategySelect())+'<div class="stack"><section><input type="search" placeholder="Search queries or models" aria-label="Search queries or models"><div id="list"></div></section></div>'
 const search=$('input')
 search.oninput=()=>listing(rows.filter(r=>[r.prompt,r.benchmark,r.category,pretty(chosen(r).selected_model)].join(' ').toLowerCase().includes(search.value.toLowerCase())))
 search.oninput()
}
function directory(){
 main.innerHTML=heading('Evaluator models ordered by relative cost. A factor of 1 represents GPT-4.')+'<div class="stack"><section><h2>Model roster</h2>'+table(['Model','Identifier','Routing tier','Cost factor'],Object.entries(models).sort((a,b)=>a[1].cost_tier-b[1].cost_tier).map(([k,m])=>[esc(pretty(k)),esc(k),m.cost_tier<=.2?'Lightweight':m.cost_tier<.7?'Mid-range':'Frontier',m.cost_tier]))+'</section></div>'
}
function settings(){
 main.innerHTML=heading('Configure live requests for this browser session.')+`<form class="stack"><section class="stack"><h2>API connection</h2><label>Backend URL<input required type="url" value="${esc(api)}" id="url"></label><p>Start the FastAPI server for live prompts. Saved benchmarks work offline.</p></section>
 <section class="stack"><h2>Generation defaults</h2><label>Routing strategy${strategySelect()}</label>
 <label>Temperature<input id="temp" required type="number" min="0" max="1.5" step=".05" value="${prefs.temperature}"></label>
 <label>Maximum output tokens<input id="tokens" required type="number" min="128" max="2048" step="64" value="${prefs.max_tokens}"></label>
 <label><input id="cache" type="checkbox" ${prefs.use_cache?'checked':''}> Enable semantic cache</label>
 <button class="primary">Save and check connection</button><p role="status"></p></section></form>
 <div class="stack"><button id="clear">Clear semantic cache</button></div>`
 $('main form').onsubmit=async e=>{
  e.preventDefault()
  const url=new URL($('#url').value)
  if(!['http:','https:'].includes(url.protocol))return modal('Invalid address','Use HTTP or HTTPS.')
  localStorage.api=api=url.href.replace(/\/+$/,'')
  strategy=$('#strategy').value
  Object.assign(prefs,{temperature:+$('#temp').value,max_tokens:+$('#tokens').value,use_cache:$('#cache').checked})
  const status=$('[role=status]')
  status.textContent='Checking…'
  await health()
  status.textContent='Settings saved · '+$('#health').textContent
 }
 if(hosted){
  $('#clear').hidden=true
  $('#clear').style.display='none'
  $('#url').closest('section').hidden=true
  $('#tokens').max='512'
 }
 $('#clear').onclick=async()=>{
  if(!confirm('Delete all cached responses at '+api+'?'))return
  try{await request('cache/clear',{});modal('Cache cleared','Cached responses removed.')}
  catch(e){modal('Could not clear cache',esc(e.message))}
 }
}
function scores(predictions){
 const sorted=predictions.filter(m=>Number.isFinite(m.composite_score)).sort((a,b)=>b.composite_score-a.composite_score)
 if(!sorted.length)return '<p>No utility scores returned.</p>'
 const max=Math.max(...sorted.map(m=>Math.abs(m.composite_score)),.001)
 const keys=Object.keys(sorted[0])
 return '<h2>Model ranking</h2><p>Sorted by composite utility, highest first.</p>'+sorted.slice(0,5).map((m,i)=>`<div class="rank"><span class="index">0${i+1}</span>${esc(pretty(m.model_name))}<div class="bar"><div style="width:${Math.max(0,m.composite_score)*100/max}%"></div></div><b>${m.composite_score.toFixed(3)}</b></div>`).join('')+'<details><summary>All scores ('+sorted.length+' models)</summary>'+table(keys.map(pretty),sorted.map(m=>keys.map(k=>esc(typeof m[k]==='number'?Number(m[k].toFixed(3)):m[k]))))+'</details>'

}
const drafts={}, outputs={}, busy=new Set()
function work(){
 const key=page, retry=key==='retry', compare=key==='compare'
 const samples={'Learn a concept':'Explain binary search using a sorted list of five numbers.', 'Write code':'Write a C++ function to find the first repeated number in an array.', 'Solve a problem':'What is 37 times 19? Give just the integer.'}
 const title=compare?'Compare models':retry?'Inspect retries':'What would you like to ask?'
 const subtitle=compare?'See predicted scores without generating an answer.':retry?'See which models tried to answer your question.':'Orchestrix picks a model and checks the answer for you.'
 const tools=retry?'<label>Maximum retries<input required type="number" min="1" max="5" value="3"></label>':compare?strategySelect():'<label>Model<select id="override">'+targetOptions()+'</select></label><label>Strategy'+strategySelect()+'</label>'
 main.innerHTML=`<div class="desk"><h1>${title}</h1><p>${subtitle}</p>
 <form><section class="composer"><textarea required aria-label="Your question" placeholder="Type your question here…">${esc(drafts[key])}</textarea>
 <div class="flex between wrap toolbar"><button type="button" id="reset">Clear</button><button class="primary" type="submit">${compare?'Compare models':retry?'Run check':'Ask Orchestrix'} ${icon('send')}</button></div></section>
 <div class="examples">${Object.keys(samples).map(k=>'<button type="button">'+k+'</button>').join('')}</div>
 <details class="controls"><summary>${retry?'Retry settings':'Model settings'}</summary><div class="flex wrap">${tools}</div></details>
 </form><div id="output" aria-live="polite" class="stack">${outputs[key]||''}</div></div>`
 const input=$('textarea'), button=$('[type=submit]'), output=$('#output')
 button.disabled=busy.has(key)
 input.oninput=()=>drafts[key]=input.value
 input.onkeydown=e=>{if((e.ctrlKey||e.metaKey)&&e.key==='Enter'){e.preventDefault();if(!busy.has(key))input.form.requestSubmit()}}
 $('#reset').onclick=()=>{input.value='';input.oninput();if(!busy.has(key))outputs[key]=output.innerHTML='';input.focus()}
 document.querySelectorAll('.examples button').forEach(b=>b.onclick=()=>{input.value=samples[b.textContent];input.oninput();input.focus()})
 $('main form').onsubmit=async e=>{
  e.preventDefault()
  const prompt=input.value.trim()
  if(!prompt)return input.focus()
  const payload=retry?{prompt,max_retries:+$('main input').value,use_cache:prefs.use_cache}:compare?{prompt,strategy}:{prompt,strategy,...prefs,force_model:$('#override').value||null}
  if(busy.has(key))return
  busy.add(key)
  button.disabled=true
  outputs[key]=output.innerHTML='<section>Working on your question…</section>'
  try{
   const d=await request(retry?'ask':compare?'predict-scores':'route',payload)
   const ranks=d.predictions||d.model_predictions
   outputs[key]=resultView(d,prompt,compare,retry,ranks)
   if(page===key){
    $('#output').innerHTML=outputs[key]
    $('#output').scrollIntoView({block:'start'})
   }
  }catch(error){
   const message=error instanceof TypeError?'Could not reach the API. Start the backend or check its address in Settings.':error.message
   outputs[key]='<section><h2>Request failed</h2><pre>'+esc(message)+'</pre><a class="link" href="#settings">Check API settings →</a></section>'
  }finally{
   busy.delete(key)
   if(page===key){$('#output').innerHTML=outputs[key]; $('[type=submit]').disabled=false}
   health()
  }
 }
}
function switchPage(){
 modal('Switch page','<div class="page-list">'+Object.keys(pages).map(nav).join('')+'</div>')
 $('.page-list a[href="#'+page+'"]').setAttribute('aria-current','page')
 $('.page-list').onclick=e=>{if(e.target.closest('a'))$('dialog').close()}
}
$('#current').onclick=switchPage
$('#workspace').onclick=()=>{
 if(history.state?.previousPage)history.back()
 else if(page!=='dashboard')location.hash='dashboard'
 else switchPage()
}
// Mark only in-app entries. Never navigate back to an unrelated site.
function navigate(){
 const next=location.hash.slice(1)
 if(!history.state?.workspaceEntry){
  const previousPage=page && page!==next && Object.hasOwn(pages,next)?page:null
  history.replaceState({workspaceEntry:true,previousPage},'')
 }
 render()
}
function render(){
 closeMenu()
 page=location.hash.slice(1)
 if(!Object.hasOwn(pages,page))page='studio'
 $('#current').textContent=pages[page]
 const previous=history.state?.previousPage
 const action=previous?'Back to '+pages[previous]:page==='dashboard'?'Switch page':'Go to Dashboard'
 $('#workspace').title='Workspace: '+action
 $('#workspace').setAttribute('aria-label','Workspace: '+action)
 document.querySelectorAll('aside a').forEach(a=>a.classList.toggle('active',a.hash==='#'+page))
 if(!data&&['dashboard','log','models'].includes(page))main.innerHTML='<section>Benchmark results unavailable. Check benchmark_results.json and reload.</section>'
 else ( {dashboard,log:logPage,models:directory,settings}[page] || work )()
 if($('#strategy')&&page!=='settings')$('#strategy').onchange=e=>{
  strategy=e.target.value
  if(page==='dashboard'||page==='log')render()
 }
 window.scrollTo(0,0)
}
document.addEventListener('click',e=>{
 const link=e.target.closest('a[href^="#"]')
 if(!link)return
 if(link.closest('aside'))closeMenu()
 if(link.hash==='#'+page && !e.ctrlKey && !e.metaKey && !e.shiftKey)e.preventDefault()
})
health()
const snapshot=$('#snapshot')
const results=snapshot?Promise.resolve(JSON.parse(snapshot.textContent)):fetch('/results').then(r=>r.json())
results.then(b=>{
 rows=b.detailed_query_records
 models=rows[0].all_model_scores
 data=b
}).catch(console.error).finally(()=>{onhashchange=navigate;navigate()})
