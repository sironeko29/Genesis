"""Species-shared CPU PPO with per-individual GAE and dynamic lifetimes."""
from pathlib import Path
import os
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical
from .environment import Ecosystem, Config
from .genetics import OBS_SIZE

class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.body = nn.Sequential(nn.Linear(OBS_SIZE,96),nn.Tanh(),nn.Linear(96,64),nn.Tanh())
        self.actor = nn.Linear(64,7)
        self.critic = nn.Linear(64,1)
    def forward(self,x):
        h = self.body(x)
        return Categorical(logits=self.actor(h)),self.critic(h).squeeze(-1)

class Trainer:
    def __init__(self, config=None, seed=42):
        torch.set_num_threads(1)
        torch.manual_seed(seed)
        self.rng = np.random.default_rng(seed)
        self.env = Ecosystem(config)
        self.policies = [Policy(),Policy()]
        self.policies += [Policy(),Policy()]
        self.optimizers = [torch.optim.Adam(p.parameters(),lr=3e-4) for p in self.policies]
        self.enabled = [True,True]
        self.group_steps = [0]*4
        self.group_updates = [0]*4
        self.revision = 0
        self.metadata = {}
        self.loaded_version = 3
        self.steps = 0
        self.updates = 0
        self.episodes = 0
        self.last_loss = {}

    @torch.no_grad()
    def act(self,obs):
        actions,logs,values = {},{},{}
        for s,p in enumerate(self.policies):
            ids = [i for i in obs if self.env.agents[i].policy_group==s]
            if not ids:
                continue
            d,v = p(torch.from_numpy(np.stack([obs[i] for i in ids])))
            a = d.sample()
            lp = d.log_prob(a)
            for k,i in enumerate(ids):
                actions[i],logs[i],values[i] = int(a[k]),float(lp[k]),float(v[k])
        return actions,logs,values

    def train_block(self, ticks=64):
        buffers = [[],[],[],[]]
        obs = self.env.observe()
        for _ in range(ticks):
            if not obs:
                break
            species = {i:a.policy_group for i,a in self.env.agents.items()}
            actions,logs,values = self.act(obs)
            nxt,rewards,done,_ = self.env.step(actions)
            for i in obs:
                if species[i]>=2 or not (self.enabled[species[i]] and self.env.config.evolution.learning):continue
                buffers[species[i]].append((i,obs[i],actions[i],logs[i],values[i],rewards[i],done[i],self.episodes))
            self.steps += len(obs)
            for group in species.values(): self.group_steps[group] += 1
            obs = nxt
        _,_,bootstrap = self.act(obs)
        report = {}
        for s,rows in enumerate(buffers):
            if not rows or s>=2 or not (self.enabled[s%2] and self.env.config.evolution.learning):
                continue
            n = len(rows)
            advantages = np.zeros(n,np.float32)
            future = {}  # (episode,id) -> next value, next advantage
            for j in range(n-1,-1,-1):
                i,_,_,_,value,reward,dead,episode = rows[j]
                key = (episode,i)
                next_v,next_a = future.get(key,(bootstrap.get(i,0.) if episode==self.episodes else 0.,0.))
                if dead:
                    next_v,next_a = 0.,0.
                advantage = reward + .99*next_v-value + .99*.95*next_a
                advantages[j] = advantage
                future[key] = (value,advantage)
            x = torch.from_numpy(np.stack([r[1] for r in rows]))
            acts = torch.tensor([r[2] for r in rows])
            old_log = torch.tensor([r[3] for r in rows])
            old_values = torch.tensor([r[4] for r in rows])
            adv = torch.from_numpy(advantages)
            returns = adv + old_values
            adv = (adv-adv.mean())/(adv.std(unbiased=False)+1e-8)
            losses = []
            kls = []
            for epoch in range(4):
                for inds in np.array_split(self.rng.permutation(n),max(1,(n+255)//256)):
                    d,v = self.policies[s](x[inds])
                    log = d.log_prob(acts[inds])
                    ratio = (log-old_log[inds]).exp()
                    actor = -torch.minimum(ratio*adv[inds],ratio.clamp(.8,1.2)*adv[inds]).mean()
                    loss = actor + .5*(v-returns[inds]).square().mean() - .01*d.entropy().mean()
                    self.optimizers[s].zero_grad()
                    loss.backward()
                    nn.utils.clip_grad_norm_(self.policies[s].parameters(),.5)
                    self.optimizers[s].step()
                    losses.append(float(loss.detach()))
                    kls.append(float(((ratio-1)-(log-old_log[inds])).mean().detach()))
                if np.mean(kls[-max(1,(n+255)//256):]) > .03:
                    break
            self.group_updates[s] += 1
            report[str(s)] = dict(loss=float(np.mean(losses)),approx_kl=float(np.mean(kls)),samples=n)
        self.updates += int(bool(report))
        self.last_loss = report
        return report

    def save(self,path):
        path = Path(path)
        path.parent.mkdir(parents=True,exist_ok=True)
        state = dict(version=3,metadata=self.metadata,enabled=self.enabled,group_steps=self.group_steps,group_updates=self.group_updates,revision=self.revision,env=self.env.state_dict(),policies=[p.state_dict() for p in self.policies],
                     optimizers=[o.state_dict() for o in self.optimizers],steps=self.steps,updates=self.updates,
                     episodes=self.episodes,last_loss=self.last_loss,rng=self.rng.bit_generator.state,
                     torch_rng=torch.get_rng_state())
        temp = path.with_suffix('.tmp')
        torch.save(state,temp)
        os.replace(temp,path)

    def load(self,path):
        # Checkpoints contain Python state. Only load locally trusted files.
        state = torch.load(path,map_location='cpu',weights_only=False)
        if state['version'] not in (1,2,3):
            raise ValueError('Unsupported checkpoint')
        self.env.load_state_dict(state['env'])
        for p,s in zip(self.policies,state['policies']): p.load_state_dict(upgrade_policy(s))
        for o,s in zip(self.optimizers,state['optimizers']):
            for slot in s['state'].values():
                for key,v in slot.items():
                    if torch.is_tensor(v) and v.ndim==2 and v.shape[1]==204:
                        expanded=torch.zeros((v.shape[0],OBS_SIZE));expanded[:,:204]=v;slot[key]=expanded
            o.load_state_dict(s)
        self.steps,self.updates,self.episodes = state['steps'],state['updates'],state['episodes']
        self.last_loss = state['last_loss']
        self.rng.bit_generator.state = state['rng']
        torch.set_rng_state(state['torch_rng'])
        self.enabled=state.get('enabled',[True,True])
        self.group_steps=state.get('group_steps',[0]*4)
        self.group_updates=state.get('group_updates',[0]*4)
        self.revision=state.get('revision',0)
        self.metadata=state.get('metadata',{})
        self.loaded_version=state['version']

    def control(self,species,action):
        if species not in (0,1): raise ValueError('種族が不正です')
        if action in ('freeze','resume'):
            self.enabled[species] = action=='resume'
        elif action=='reset':
            self.policies[species]=Policy()
            self.optimizers[species]=torch.optim.Adam(self.policies[species].parameters(),lr=3e-4)
        else: raise ValueError('不明な方策操作')
        self.revision+=1

    def save_policy(self,path,species,group='trained'):
        g=species+(2 if group=='untrained' else 0)
        torch.save(dict(version=3,species=species,group=g,policy=self.policies[g].state_dict()),path)

    def load_policy(self,path,species):
        data=torch.load(path,map_location='cpu',weights_only=True)
        if data['species']!=species: raise ValueError('保存方策の種族が一致しません')
        self.policies[species].load_state_dict(upgrade_policy(data['policy']))
        self.optimizers[species]=torch.optim.Adam(self.policies[species].parameters(),lr=3e-4)
        self.revision+=1

def upgrade_policy(state):
    state=dict(state)
    w=state['body.0.weight']
    if w.shape[1]==204:
        expanded=torch.zeros((w.shape[0],OBS_SIZE),dtype=w.dtype)
        expanded[:,:204]=w;state['body.0.weight']=expanded
    elif w.shape[1]!=OBS_SIZE:raise ValueError('未対応の観測サイズです')
    return state
