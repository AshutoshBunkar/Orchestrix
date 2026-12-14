// Model text is untrusted. Escape literals and emit only known formatting tags.
function formula(source){
 const symbols={times:'×',cdot:'·',div:'÷',pm:'±',le:'≤',leq:'≤',ge:'≥',geq:'≥',neq:'≠',approx:'≈',infty:'∞',to:'→',rightarrow:'→',Rightarrow:'⇒',sum:'∑',pi:'π',theta:'θ',Theta:'Θ',Omega:'Ω',alpha:'α',beta:'β',Delta:'Δ',lambda:'λ',sigma:'σ',mu:'μ',in:'∈',log:'log',ln:'ln',sin:'sin',cos:'cos'}
 return esc(source).replace(/\\(?:left|right)\b/g,'').replace(/\\[a-zA-Z]+/g,m=>symbols[m.slice(1)]||m)
  .replace(/\\(?:text|mathrm|mathbf|mathcal|operatorname)\{([^{}]*)\}/g,'$1')
  .replace(/\\sqrt\{([^{}]+)\}/g,'√($1)')
  .replace(/\\frac\{([^{}]+)\}\{([^{}]+)\}/g,'<span class="fraction"><span>$1</span><span>$2</span></span>')
  .replace(/([_^])(?:\{([^{}]+)\}|([a-zA-Z0-9]))/g,(_,op,a,b)=>op==='^'?'<sup>'+(a||b)+'</sup>':'<sub>'+(a||b)+'</sub>')
}
function inlineText(source){
 const tokens=[]
 const save=html=>'\u0000'+(tokens.push(html)-1)+'\u0000'
 const text=source.replace(/\0/g,'').replace(/`([^`]+)`/g,(_,code)=>save('<code>'+esc(code)+'</code>'))
  .replace(/\\\((.*?)\\\)|\\\[(.*?)\\\]|\$\$(.+?)\$\$|\$([^\s$][^$]*?)\$/g,(_,a,b,c,d)=>save('<span class="math">'+formula(a||b||c||d)+'</span>'))
  .replace(/\\([*_#~$()[\]{}])/g,(_,v)=>save(esc(v)))
 return esc(text).replace(/\[([^\]]+)\]\((https?:\/\/[^\s)\x00]+)\)/g,(_,label,url)=>save('<a target="_blank" rel="noopener noreferrer" href="'+url+'">'+label+'</a>'))
  .replace(/\*\*(.+?)\*\*|__(.+?)__/g,(_,a,b)=>'<strong>'+(a||b)+'</strong>')
  .replace(/(^|[\s(])\*([^\s*][^*]*?)\*(?=$|[\s.,!?:;)])/g,'$1<em>$2</em>')
  .replace(/~~(.+?)~~/g,'<del>$1</del>').replace(/\u0000(\d+)\u0000/g,(_,i)=>tokens[i])
}
function answerHTML(value){
 let text=String(value??'').trim()
 if(text.startsWith('"')&&text.endsWith('"')){
  try{const decoded=JSON.parse(text);if(typeof decoded==='string' && /\\[nt"]/.test(text))text=decoded}catch{}
 }
 const lines=text.replace(/\r\n?/g,'\n').split('\n')
 const chunks=[]
 const cells=s=>s.trim().replace(/^\||\|$/g,'').split('|').map(x=>x.trim())
 const bullet=/^(\d+[.)]|[-+*•])\s+(.+)/
 for(let i=0;i<lines.length;i++){
  const line=lines[i].trim()
  if(!line)continue
  const fence=line.match(/^(```|~~~)(.*)$/)
  if(fence){
   const code=[]
   while(i+1<lines.length&&!lines[++i].trim().startsWith(fence[1]))code.push(lines[i])
   chunks.push('<div class="snippet"><div class="flex between"><b>'+esc(fence[2]||'Code')+'</b><button data-copy="code">Copy code</button></div><pre><code>'+esc(code.join('\n'))+'</code></pre></div>')
  }else if(line==='$$'||line==='\\['){
   const math=[],end=line==='$$'?'$$':'\\]'
   while(i+1<lines.length&&lines[++i].trim()!==end)math.push(lines[i])
   chunks.push('<div class="math display">'+formula(math.join(' '))+'</div>')
  }else if(line.includes('|')&&lines[i+1]?.includes('|')&&cells(lines[i+1]).every(v=>/^:?-{2,}:?$/.test(v))){
   i++
   const row=(s,t)=>'<tr>'+cells(s).map(c=>'<'+t+'>'+inlineText(c)+'</'+t+'>').join('')+'</tr>'
   let body=''
   while(lines[i+1]?.includes('|'))body+=row(lines[++i],'td')
   chunks.push('<div class="scroll"><table><thead>'+row(line,'th')+'</thead><tbody>'+body+'</tbody></table></div>')
  }else if(/^#{1,6}\s/.test(line)){
   chunks.push('<h3>'+inlineText(line.replace(/^#+\s+/,''))+'</h3>')
  }else if(/^([-*_])\1{2,}$/.test(line))chunks.push('<hr>')
  else if(bullet.test(line)){
   const ordered=/^\d/.test(line),tag=ordered?'ol':'ul'
   let items=''
   do{
    const [,mark,body]=lines[i].trim().match(bullet)
    items+='<li'+(ordered?' value="'+parseInt(mark)+'"':'')+'>'+inlineText(body)+'</li>'
    if(!bullet.test(lines[i+1]?.trim()||'')||ordered!==/^\d/.test(lines[i+1].trim()))break
    i++
   }while(true)
   chunks.push('<'+tag+'>'+items+'</'+tag+'>')
  }else if(line.startsWith('>'))chunks.push('<blockquote>'+inlineText(line.slice(1))+'</blockquote>')
  else chunks.push('<p>'+inlineText(line)+'</p>')
 }
 return chunks.join('')
}
function resultView(d,prompt,compare,retry,ranks){
 const response=d.response_text??d.response??''
 const meta=d.metadata||{}
 const attempts=meta.attempts?.map(a=>a.provider+' / '+a.model+' — '+a.outcome).join('\n')
 const facts=compare?[['Models evaluated',ranks?.length],['Strategy',strategies[d.strategy_used]||d.strategy_used]]:
  [['Source',(d.cached?'Cache · ':'')+(meta.provider||'Unknown')],
   ['Research pick',meta.recommended_model],['Requested model',meta.requested_model],
   ['Provider report',meta.reported_model||'Unconfirmed'],
   [retry?'Eliminated':'Latency',retry?d.eliminated_models?.map(pretty).join(', ')||'None':d.latency_ms!=null?Number(d.latency_ms).toFixed(1)+' ms':'—'],
   ['Retries',d.retries??d.evaluation?.retry_count??0],['Validation',d.evaluation?.status?pretty(d.evaluation.status):null]]
 const usage=meta.usage
 if(!compare && usage){
  facts.push(['Input tokens',usage.input_tokens??'Unknown'],['Output tokens',usage.output_tokens??'Unknown'],
   ['Est. token cost',usd(usage.estimated_usd)],['Provider calls',usage.calls.length])
  if(d.cached)facts.push(['Est. avoided',usd(usage.avoided_usd)])
  if(retry)facts.push(['Latency',usage.latency_ms+' ms'])
 }
 const notes=[['Generation attempts',attempts],['Routing decision',d.routing_reasoning],['Validation notes',d.evaluation?.evaluation_notes]].filter(([,text])=>text)
 const grid='<dl>'+facts.filter(([,v])=>v!=null).map(([label,v])=>'<div><dt>'+label+'</dt><dd>'+esc(v)+'</dd></div>').join('')+'</dl>'
 const ranking=ranks?.length?scores(ranks):''
 if(compare)return '<section class="result"><div class="eyebrow">Top prediction</div><h2>'+esc(pretty(d.top_recommended_model||'Unknown'))+'</h2>'+grid+ranking+'</section>'
 const label=[d.cached?'Cached answer':meta.provider, d.selected_model,usage?.latency_ms!=null?(usage.latency_ms/1000).toFixed(2)+' s':null].filter(Boolean).join(' · ')
 return '<section class="reply"><div class="flex between"><h2>Answer</h2><button data-copy="answer">Copy answer</button></div><p>'+esc(label)+'</p><div class="answer">'+answerHTML(response)+'</div></section>'+
 '<section><details><summary>How this answer was generated</summary>'+grid+
 '<h3>Your question</h3><pre>'+esc(prompt)+'</pre>'+notes.map(([title,body])=>'<h3>'+title+'</h3><div class="answer">'+answerHTML(body)+'</div>').join('')+'</details>'+
 (ranking?'<details><summary>Compare research scores</summary>'+ranking+'</details>':'')+'</section>'

}
document.addEventListener('click',async e=>{
 const btn=e.target.closest('button[data-copy]')
 if(!btn)return
 const code=btn.dataset.copy==='code'
 const node=code?btn.closest('.snippet').querySelector('code'):btn.closest('section').querySelector('.answer')
 const original=code?'Copy code':'Copy answer'
 try{
  const copy=node.cloneNode(true)
  copy.querySelectorAll('.snippet .flex').forEach(el=>el.remove())
  await navigator.clipboard.writeText(code?node.textContent:Array.from(copy.children,el=>el.innerText||el.textContent).join('\n\n'))
  btn.textContent='Copied'
 }catch{btn.textContent='Select text to copy'}
 setTimeout(()=>btn.textContent=original,1800)
})
