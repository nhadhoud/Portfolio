const canvas=document.getElementById('pong'),ctx=canvas.getContext('2d'),slider=document.getElementById('paddle');
let learner=new Agent(),saved=null,game=new Game(learner),mode='train',paused=false,left=false,right=false,previous=0,accumulator=0,lastUi=0,inspect=false;
const text=(id,value)=>document.getElementById(id).textContent=value;
function selectMode(value) {
 if(value==='pretrained'&&!saved)return;
 mode=value;game=new Game(value==='pretrained'?new Agent(saved.weights):learner);inspect=false;paused=false;text('pause','Pause');
 document.querySelectorAll('[data-mode]').forEach(b=>{b.classList.toggle('selected',b.dataset.mode===value);b.setAttribute('aria-pressed',b.dataset.mode===value);});
 text('mode-note',value==='train'?'The top paddle learns against a tracking opponent. Learning starts from random weights and does not improve every round.':value==='play'?'You control the blue paddle against this session’s learned weights. Exploration and learning are off.':'You control the blue paddle against the saved microcontroller checkpoint. Learning is off.');
 slider.disabled=value==='train';document.getElementById('speed').disabled=value!=='train';
}
document.querySelectorAll('[data-mode]').forEach(b=>b.onclick=()=>selectMode(b.dataset.mode));
document.getElementById('buttonA').onclick=()=>selectMode('train');document.getElementById('buttonB').onclick=()=>selectMode('play');
document.getElementById('pause').onclick=()=>{paused=!paused;inspect=false;text('pause',paused?'Resume':'Pause');};
document.getElementById('reset').onclick=()=>{game.scores=[0,0];game.reset();};
document.getElementById('fresh').onclick=()=>{learner=new Agent();selectMode('train');};
slider.oninput=()=>game.bottom=Number(slider.value);
document.addEventListener('keydown',e=>{if(e.target.matches('input,select,button,a'))return;if(['ArrowLeft','a','A'].includes(e.key)){left=true;e.preventDefault();}if(['ArrowRight','d','D'].includes(e.key)){right=true;e.preventDefault();}});
document.addEventListener('keyup',e=>{if(['ArrowLeft','a','A'].includes(e.key))left=false;if(['ArrowRight','d','D'].includes(e.key))right=false;});
window.addEventListener('blur',()=>{left=right=false;previous=0;});document.addEventListener('visibilitychange',()=>{previous=0;accumulator=0;});
const svg=document.getElementById('network'),ns='http://www.w3.org/2000/svg';
function element(tag,attrs,label){const n=document.createElementNS(ns,tag);for(const k in attrs)n.setAttribute(k,attrs[k]);if(label)n.textContent=label;svg.append(n);return n;}
const edges=[],hidden=[],inputText=[],outputText=[],outputs=[];
for(let j=0;j<16;j++)for(let i=0;i<6;i++)edges.push({node:element('line',{x1:220,y1:90+i*53,x2:480,y2:62+j*22,stroke:'#dce4ee','stroke-width':.7}),index:j*6+i});
for(let k=0;k<3;k++)for(let j=0;j<16;j++)edges.push({node:element('line',{x1:480,y1:62+j*22,x2:740,y2:130+k*95,stroke:'#dce4ee','stroke-width':.7}),index:112+k*16+j});
element('text',{x:180,y:30,fill:'#64748b','font-size':13},'6 STATE INPUTS');element('text',{x:420,y:30,fill:'#64748b','font-size':13},'16 ReLU NEURONS');element('text',{x:700,y:30,fill:'#64748b','font-size':13},'3 Q-VALUES');
['Ball x','Ball y','Velocity x','Velocity y','Paddle centre','Ball–paddle offset'].forEach((label,i)=>{element('text',{x:15,y:87+i*53,fill:'#3e4c60','font-size':13},label);inputText.push(element('text',{x:15,y:104+i*53,fill:'#64748b','font-size':12}));element('circle',{cx:220,cy:90+i*53,r:9,fill:'#d8e4f4'});});
for(let j=0;j<16;j++){const n=element('circle',{cx:480,cy:62+j*22,r:7,fill:'#cad9ed'}),title=document.createElementNS(ns,'title');n.append(title);hidden.push({n,title});}
for(let k=0;k<3;k++){outputs.push(element('circle',{cx:740,cy:130+k*95,r:13,fill:'#dce6f2'}));outputText.push(element('text',{x:768,y:135+k*95,fill:'#334861','font-size':15,'font-family':'monospace'}));}
element('text',{x:315,y:425,fill:'#6b7b90','font-size':12},'163 parameters including biases · linear outputs');
const cells=[];for(let i=0;i<97;i++){const n=document.createElement('button');n.className='buffer-cell';n.setAttribute('aria-label',`Replay slot ${i}`);n.onclick=()=>showTransition(i);document.getElementById('buffer').append(n);cells.push(n);}
function showTransition(i){const t=game.agent.buffer[i];text('transition',t?`Slot ${i} · ${['left','stay','right'][t.a]} · return ${t.r.toFixed(3)} · terminal ${t.done} · priority ${t.priority.toFixed(3)}\nState [${t.s.map(v=>v.toFixed(2)).join(', ')}]\nNext [${t.ns.map(v=>v.toFixed(2)).join(', ')}]`:`Slot ${i} is empty.`);}
document.getElementById('mistake').onclick=()=>{if(!game.agent.lastUpdate)return;paused=true;inspect=true;text('pause','Resume');renderUi();};
const rankRows={};
for(const type of ['priority','similar']) {
 rankRows[type]=[];
 for(let i=0;i<5;i++) {
  const row=document.createElement('tr');
  const fields=[];
  for(let j=0;j<5;j++){const td=document.createElement('td');row.append(td);fields.push(td);}
  document.getElementById(type+'-ranking').append(row);rankRows[type].push({row,fields});
 }
}
function renderRanking(a) {
 const ranking=a.ranking;
 text('ranking-note',ranking?`Sampling step ${ranking.step.toLocaleString()} · values before either weight update. Rank 1 is selected from each list; five candidates are shown, not five samples.`:'Training starts at 40 transitions. Rankings appear with the first sampling step.');
 for(const type of ['priority','similar']) rankRows[type].forEach(({row,fields},i)=>{
  const t=ranking?.[type][i];row.hidden=!t;if(!t)return;
  row.className=i===0?'selected-rank':'';
  const values=[i===0?'1 · selected':String(i+1),String(t.slot),(type==='priority'?t.priority:t.distance).toFixed(4),['Left','Stay','Right'][t.action],t.reward.toFixed(3)];
  fields.forEach((field,j)=>field.textContent=values[j]);
 });
}
function renderUi(){
 const a=game.agent,u=inspect?a.lastUpdate:null,s=u?u.s:game.state(),f=u?{h:u.h,q:u.q}:a.net.forward(s),action=u?u.a:game.action;
 inputText.forEach((n,i)=>n.textContent=s[i].toFixed(3));
 hidden.forEach(({n,title},j)=>{n.setAttribute('fill',u&&u.delta[96+j]!==0?'#c55e54':`rgba(54,103,166,${.15+.85*Math.min(1,f.h[j]/3)})`);title.textContent=`Neuron ${j+1}: activation ${f.h[j].toFixed(4)}${u?`, bias change ${u.delta[96+j].toExponential(2)}`:''}`;});
 outputs.forEach((n,k)=>n.setAttribute('fill',k===action?'#4778b9':'#dce6f2'));outputText.forEach((n,k)=>n.textContent=['Left','Stay','Right'][k]+' '+f.q[k].toFixed(3));
 edges.forEach(({node,index})=>{const d=u?u.delta[index]:0;node.setAttribute('stroke',d?'#c55e54':'#dce4ee');node.setAttribute('stroke-width',d?Math.min(3,1+Math.abs(d)*30):.7);});
 text('network-badge',u?'Paused · last training sample':'Live · current game state');text('score',game.scores.join(' : '));text('steps',learner.steps.toLocaleString());text('epsilon',(learner.epsilon*100).toFixed(1)+'%');text('rounds',learner.rounds);text('buffer-count',`${a.buffer.length} / 97 transitions`);document.getElementById('mistake').disabled=!a.lastUpdate;
 text('update-note',u?`Update ${u.step}, slot ${u.slot}: ${['left','stay','right'][u.a]} had Q ${u.q[u.a].toFixed(3)}, target ${u.target.toFixed(3)}, TD error ${u.td.toFixed(3)}. Error is clipped to [−1, 1]. Red paths received a nonzero weight change. Hover neurons for activation and bias changes. Resume for live values.`:'Blue shows the chosen action, which may be exploratory during training. Darker neurons have larger activations. Inspect an update to see the sampled past state and actual changed weights. A miss does not identify one neuron as responsible.');
 renderRanking(a);
 cells.forEach((n,i)=>{
  const p=a.ranking?.priority.findIndex(t=>t.slot===i)??-1,m=a.ranking?.similar.findIndex(t=>t.slot===i)??-1;
  const selected=a.samples.includes(i);
  n.className='buffer-cell'+(a.buffer[i]?' filled':'')+(p>=0?' priority':'')+(m>=0?' similar':'')+(selected?' sampled':'');
  n.textContent=selected?'●':'';
  n.title=`Slot ${i}${a.buffer[i]?` · current priority ${a.buffer[i].priority.toFixed(3)}`:' · empty'}${p>=0?` · priority rank ${p+1}`:''}${m>=0?` · similarity rank ${m+1}`:''}${selected?' · selected':''}`;
  n.setAttribute('aria-label',n.title);
 });
 text('priority-slot',a.samples.length?`Slot ${a.samples[0]} · highest priority`:'Waiting for 40 transitions');text('similar-slot',a.samples.length?`Slot ${a.samples[1]} · nearest scanned state`:'Waiting for 40 transitions');
}
function frame(time){
 const elapsed=previous?Math.min(time-previous,100):0;previous=time;
 if(!paused&&!document.hidden){accumulator+=elapsed*(mode==='train'?Number(document.getElementById('speed').value):1);let count=0;while(accumulator>=1000/60&&count++<120){game.tick(mode==='train',game.bottom+(Number(right)-Number(left))*2);accumulator-=1000/60;}}else accumulator=0;
 ctx.fillStyle='#070b10';ctx.fillRect(0,0,240,240);ctx.strokeStyle='#293441';ctx.setLineDash([3,5]);ctx.beginPath();ctx.moveTo(0,120);ctx.lineTo(240,120);ctx.stroke();ctx.setLineDash([]);ctx.fillStyle='#c8d3df';ctx.fillRect(game.top-30,12,60,2);ctx.fillStyle='#80b0f1';ctx.fillRect(game.bottom-30,228,60,2);ctx.fillStyle='#fff';ctx.beginPath();ctx.arc(game.x,game.y,5,0,Math.PI*2);ctx.fill();ctx.fillStyle='#8492a3';ctx.font='9px monospace';ctx.fillText(paused?'PAUSED':mode==='train'?'TRAINING':mode==='pretrained'?'SAVED DQN':'SESSION DQN',8,117);
 slider.value=game.bottom;if(time-lastUi>100){renderUi();lastUi=time;}requestAnimationFrame(frame);
}
selectMode('train');requestAnimationFrame(frame);
fetch('checkpoint.json').then(r=>{if(!r.ok)throw Error();return r.json();}).then(data=>{if(data.weights.length!==163||!data.weights.every(Number.isFinite))throw Error();saved=data;document.querySelector('[data-mode=pretrained]').disabled=false;text('checkpoint',`${data.steps.toLocaleString()} saved updates`);}).catch(()=>text('checkpoint','Unavailable; session training works'));
