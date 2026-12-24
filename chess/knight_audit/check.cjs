const fs=require('node:fs'),vm=require('node:vm'),assert=require('node:assert')
const html=fs.readFileSync('../../chess-design/knight-audit/index.html','utf-8')
const tags=[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].map(t=>t[1])
const nodes={}, rows=[]
for(const id of html.matchAll(/ id="(\w+)"/g))nodes[id[1]]={style:{},checked:true}
for(let i=0;i<15;i++)rows.push({classList:{toggle(){}}})
const doc={getElementById:id=>nodes[id],querySelectorAll:s=>s.includes('tr')?rows:[]}
const ctx=vm.createContext({document:doc,setInterval:()=>1,clearInterval:()=>{},console})
vm.runInContext(tags.join('\n'),ctx)
assert.equal(nodes.list.innerHTML.split('role="button"').length-1,15)
for(let i=0;i<15;i++){
 rows[i].onclick()
 assert(nodes.figs.innerHTML.split('<svg').length===4)
 for(let field of ['figs','tn','tips','trace','move'])assert(!/NaN|undefined|Infinity/.test((nodes[field].innerHTML||nodes[field].textContent).replace(/base64,[a-zA-Z0-9+/=]+/g,'')),[field,i])
 nodes.before.onclick();assert(+nodes.slider.value>22&&+nodes.slider.value<27)
 nodes.after.onclick();assert(+nodes.slider.value>=36&&+nodes.slider.value<=41)
 assert(nodes.film.style.backgroundImage.length>50000)
 for(let n=0;n<42;n++){nodes.slider.oninput({target:{value:n}});assert(!nodes.film.style.backgroundPosition.includes('NaN'))}
}
console.log('PASS',rows.length,'rows, all labels, overlays, before/after buttons and 630 strip indices')
