const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));
class DQN {
    constructor(weights) {
        this.w0 = Array.from({length:96}, () => (Math.random()*2-1)*Math.sqrt(2/6));
        this.b0 = Array(16).fill(0);
        this.w1 = Array.from({length:48}, () => (Math.random()*2-1)*Math.sqrt(2/16));
        this.b1 = Array(3).fill(0);
        if(weights) {
            this.w0=weights.slice(0,96); this.b0=weights.slice(96,112);
            this.w1=weights.slice(112,160); this.b1=weights.slice(160);
        }
    }
    weights() { return [...this.w0,...this.b0,...this.w1,...this.b1]; }
    forward(s) {
        const h=this.b0.map((b,j)=>Math.max(0,b+s.reduce((sum,v,i)=>sum+v*this.w0[j*6+i],0)));
        const q=this.b1.map((b,k)=>b+h.reduce((sum,v,j)=>sum+v*this.w1[k*16+j],0));
        return {h,q};
    }
    train(s,target,a) {
        const {h,q}=this.forward(s), td=target-q[a], error=clamp(td,-1,1);
        const grad=h.map((v,j)=>v>0?error*this.w1[a*16+j]:0);
        const delta=Array(163).fill(0);
        for(let j=0;j<16;j++) {
            delta[112+a*16+j]=.05*error*h[j];
            this.w1[a*16+j]+=delta[112+a*16+j];
            for(let i=0;i<6;i++) {delta[j*6+i]=.05*grad[j]*s[i];this.w0[j*6+i]+=delta[j*6+i];}
            delta[96+j]=.05*grad[j];this.b0[j]+=delta[96+j];
        }
        delta[160+a]=.05*error;this.b1[a]+=delta[160+a];
        return {s:[...s],h,q,a,target,td,delta};
    }
    softUpdate(main) {
        for(const key of ['w0','b0','w1','b1']) for(let i=0;i<this[key].length;i++) this[key][i]=.95*this[key][i]+.05*main[key][i];
    }
}
class Agent {
    constructor(weights) {
        this.net=new DQN(weights);this.target=new DQN(this.net.weights());
        this.buffer=[];this.pos=0;this.maxPriority=1;this.queue=[];
        this.steps=0;this.rounds=0;this.hits=0;this.epsilon=.3;this.lastUpdate=null;this.samples=[];
    }
    push(s,a,r,ns,done) {
        this.queue.push({s:[...s],a,r,ns:[...ns],done});
        if(this.queue.length===3) this.flush();
        if(done) while(this.queue.length) this.flush();
    }
    flush() {
        const first=this.queue[0],last=this.queue[this.queue.length-1];
        const r=this.queue.reduce((sum,t,i)=>sum+t.r*.95**i,0);
        this.buffer[this.pos]={...first,r,ns:last.ns,done:last.done,priority:this.maxPriority};
        this.pos=(this.pos+1)%97;this.queue.shift();
    }
    train(s) {
        if(this.buffer.length<40)return;
        this.steps++;this.epsilon=Math.max(0,.3-.3*this.steps/3000);
        let priority=0,similar=0,distance=Infinity;
        for(let i=1;i<this.buffer.length;i++) if(this.buffer[i].priority>this.buffer[priority].priority)priority=i;
        for(let i=0;i<this.buffer.length;i+=4) {
            const d=s.reduce((sum,v,k)=>sum+(v-this.buffer[i].s[k])**2,0);
            if(d<distance){distance=d;similar=i;}
        }
        const entries=this.buffer.map((t,i)=>({slot:i,priority:t.priority,distance:s.reduce((sum,v,k)=>sum+(v-t.s[k])**2,0),action:t.a,reward:t.r}));
        this.ranking={
            step:this.steps,
            priority:[...entries].sort((a,b)=>b.priority-a.priority||a.slot-b.slot).slice(0,5),
            similar:entries.filter(t=>t.slot%4===0).sort((a,b)=>a.distance-b.distance||a.slot-b.slot).slice(0,5)
        };
        this.samples=[priority,similar];
        for(const i of this.samples) {
            const t=this.buffer[i],q=this.net.forward(t.ns).q;
            const best=q.indexOf(Math.max(...q));
            const target=t.r+(t.done?0:.95**3*this.target.forward(t.ns).q[best]);
            this.lastUpdate={...this.net.train(t.s,target,t.a),slot:i,step:this.steps};
            t.priority=Math.abs(this.lastUpdate.td)+.01;this.maxPriority=Math.max(this.maxPriority,t.priority);
        }
        if(this.steps%5===0)this.target.softUpdate(this.net);
    }
}
class Game {
    constructor(agent) {this.agent=agent;this.scores=[0,0];this.reset();}
    reset() {
        this.x=5+Math.random()*230;this.y=60;this.vx=Math.random()<.5?-.5:.5;this.vy=.5;
        this.speed=1;this.top=120;this.bottom=120;this.prev=null;this.reward=0;
        this.agent.queue=[];
    }
    state() {return [this.x/240,this.y/240,this.vx,this.vy,this.top/240,clamp((this.x-this.top)/30,-1,1)];}
    tick(training, human) {
        const a=this.agent,s=this.state();
        if(training&&this.prev) {
            const r=this.reward+(this.vy<0?.05*(1-Math.abs(this.x-this.top)/240):0);
            a.push(this.prev.s,this.prev.action,r,s,false);a.train(s);this.reward=0;
        }
        const q=a.net.forward(s).q;
        const action=training&&Math.random()<a.epsilon?Math.floor(Math.random()*3):q.indexOf(Math.max(...q));
        this.action=action;this.top=clamp(this.top+(action-1)*2,30,210);
        this.bottom=training?clamp(this.bottom+(Math.abs(this.x-this.bottom)>1?Math.sign(this.x-this.bottom)*2:0),30,210):clamp(human,30,210);
        this.prev={s,action};this.x+=this.vx*5*this.speed;this.y+=this.vy*5*this.speed;
        if(this.x<5){this.x=5;this.vx=-this.vx;}if(this.x>235){this.x=235;this.vx=-this.vx;}
        let end=0;
        if(this.y<5)end=-1;else if(this.y>235)end=1;
        else if(this.vy<0&&this.y-5<=14&&this.y-5>=7&&Math.abs(this.x-this.top)<=30){this.y=19;this.vy=-this.vy;this.vx=clamp((this.x-this.top)/30,-1,1)*.8;this.speed=Math.min(2,this.speed+.04);this.reward+=1;if(training)a.hits++;}
        else if(this.vy>0&&this.y+5>=228&&this.y+5<=233&&Math.abs(this.x-this.bottom)<=30){this.y=223;this.vy=-this.vy;this.vx=clamp((this.x-this.bottom)/30,-1,1)*.8;this.speed=Math.min(2,this.speed+.04);}
        if(end) {
            this.scores[end>0?0:1]++;
            if(training){const distance=Math.abs(this.x-(end<0?this.top:this.bottom));a.push(s,action,this.reward+end*(3+Math.min(1,distance/120)*2),s,true);for(let i=0;i<5;i++)a.train(s);a.rounds++;}
            this.reset();
        }
    }
}
if(typeof module!=='undefined')module.exports={DQN,Agent,Game};
