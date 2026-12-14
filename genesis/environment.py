"""Dynamic two-species world. No pursuit, escape, or population rescue rules."""
from dataclasses import dataclass,asdict,field,fields
from collections import deque
import copy
import numpy as np
from gymnasium import spaces
from .config import Config,SpeciesConfig,NEW_ONLY
from .legacy_environment import DIRECTIONS,ACTIONS
from .genetics import GENES,OBS_SIZE,BODY_SCALE,initial_genes,expressed,phenotype,mutation_changes,distribution,digest

@dataclass
class Individual:
    id:int
    species:int
    x:int
    y:int
    heading:int
    energy:float=65.
    health:float=100.
    age:int=0
    generation:int=0
    cooldown:int=0
    total_reward:float=0.
    policy_group:int=0
    overrides:dict=field(default_factory=dict)
    move_credit:float=0.
    current_action:str='rest'
    recent_actions:list=field(default_factory=list)
    path:list=field(default_factory=list)
    meals:int=0
    kills:int=0
    births:int=0
    death_cause:str=''
    death_tick:int|None=None
    genes:dict=field(default_factory=dict)
    birth_genes:dict=field(default_factory=dict)
    birth_expression:dict=field(default_factory=dict)
    temporary_genes:dict=field(default_factory=dict)
    mutations:list=field(default_factory=list)
    parent_id:int|None=None
    lineage_id:int=0
    mutation_carrier:bool=False
    birth_tick:int=0
    founder_genes:dict=field(default_factory=dict)

class Ecosystem:
    def __init__(self,config=None):
        self.config=config or Config()
        self.action_space=spaces.Discrete(7)
        self.observation_space=spaces.Box(0,1,(OBS_SIZE,),np.float32)
        self.reset()
    def reset(self):
        c=self.config;self.rng=np.random.default_rng(c.seed)
        self.obstacles=self.rng.random((c.height,c.width))<c.obstacle_fraction
        self.food=(self.rng.random((c.height,c.width))<.25)&~self.obstacles
        self.agents={};self.next_id=0;self.tick=0;self.transitions=0;self.reward_sum=0.
        self.counts=dict(deaths=0,births=0,food_consumed=0,kills=0,death_age_sum=0)
        self.stats=[self.empty_stats(),self.empty_stats()]
        self.genetics_rng=np.random.default_rng(c.seed ^ 0x47454E45);self.trait_cache={};self.gene_revision=0;self._dna_metrics_cache=None
        self.evolution_stats=[dict(events=0,marked=0),dict(events=0,marked=0)]
        self.genetic_records=deque(maxlen=16000);self.lineages={};self.extinct_lineages=deque(maxlen=100);self.extinct_lineage_count=0
        self.dead={};self.final_records=deque(maxlen=16000);self.events=deque(maxlen=1000)
        cells=np.argwhere(~self.obstacles);self.rng.shuffle(cells)
        for i,(y,x) in enumerate(cells[:c.initial_population]):
            self._birth(int(i<round(c.initial_population*c.predator_fraction)),int(x),int(y))
        self._cap_food()
        return self.observe()
    @staticmethod
    def empty_stats():
        return dict(deaths=0,births=0,death_age_sum=0,reward_sum=0.,steps=0,food_attempts=0,food_success=0,
            attack_attempts=0,attack_hits=0,kills=0,birth_attempts=0,birth_blocked_cap=0,energy_gained=0.,energy_spent=0.,
            actions=[0]*7,causes=dict(starvation=0,predation=0,energy=0,other=0,experimenter=0))
    def traits(self,a):
        if a.id not in self.trait_cache:
            d=dict(vars(self.config.species[a.species]));d.update(a.overrides)
            self.trait_cache[a.id]=phenotype(d,a,self.config.evolution,self.config.max_age)
        return self.trait_cache[a.id]
    def _birth(self,species,x,y,generation=0,energy=65.,group=None,overrides=None,health=None,parent=None):
        i=self.next_id;self.next_id+=1
        a=Individual(i,species,x,y,int(self.rng.integers(4)),generation=generation,policy_group=species if group is None else group,overrides=copy.deepcopy(overrides or {}))
        a.birth_tick=self.tick
        self.initialize_genome(a,parent)
        t=self.traits(a);a.energy=min(energy,t['max_energy']);a.health=t['max_health'] if health is None else min(health,t['max_health']);a.path=[[x,y]]
        self.agents[i]=a;return i
    def _cap_food(self):
        if self.config.food_max>=self.config.width*self.config.height:return
        cells=np.argwhere(self.food)
        if len(cells)>self.config.food_max:
            excess=cells[self.rng.permutation(len(cells))[:len(cells)-self.config.food_max]]
            self.food[excess[:,0],excess[:,1]]=False
    def observe(self):
        c=self.config;pad=8
        planes=np.zeros((4,c.height+16,c.width+16),np.float32);planes[1]=1
        planes[0,8:-8,8:-8]=self.food;planes[1,8:-8,8:-8]=self.obstacles
        for a in self.agents.values():planes[2+a.species,a.y+8,a.x+8]=1
        obs={}
        for i,a in self.agents.items():
            # Fixed 7x7 policy interface; larger sensors use nearest sampling.
            s=c.species[a.species];o=a.overrides;t=self.traits(a)
            radius=t['vision']
            if radius==3:patch=planes[:,a.y+5:a.y+12,a.x+5:a.x+12].copy()
            else:
                idx=np.rint(np.linspace(-radius,radius,7)).astype(int)
                patch=planes[:,(a.y+pad+idx)[:,None],a.x+pad+idx].copy()
            if radius==3:patch[2+a.species,3,3]=0
            else:patch[2+a.species][np.ix_(idx==0,idx==0)]=0
            stats=[max(0,min(1,a.energy/t['max_energy'])),max(0,min(1,a.health/t['max_health'])),min(a.age/t['lifespan'],1),min(a.cooldown/max(1,t['birth_interval']),1)]
            body=[t['fertility']*bool(t['reproduction']) if k=='reproduction' else t[k]*t.get('consumption_multiplier',1.) if k in ('base_cost','action_cost') else t[k] for k in GENES]
            g=expressed(a)
            own=[min(1,max(0,v/scale)) for v,scale in zip(body,BODY_SCALE)]+[min(1,max(0,g[k]/4)) for k in GENES]
            obs[i]=np.concatenate([patch.ravel(),stats,[float(a.heading==d) for d in range(4)],own]).astype(np.float32)
        return obs
    def _death(self,a,occupied,cause='other'):
        if a.id not in self.agents:return
        self.gene_revision+=1
        a.death_cause=cause;a.death_tick=self.tick
        self.counts['deaths']+=1;self.counts['death_age_sum']+=a.age
        st=self.stats[a.species];st['deaths']+=1;st['death_age_sum']+=a.age;st['causes'][cause]+=1
        occupied.pop((a.x,a.y),None);del self.agents[a.id];self.trait_cache.pop(a.id,None)
        line=self.lineages[a.lineage_id];line['alive']-=1
        if line['alive']==0:
            line['extinct_tick']=self.tick;self.extinct_lineages.append(dict(line));self.extinct_lineage_count+=1;del self.lineages[a.lineage_id]
        self.dead[a.id]=dict(asdict(a),traits=copy.deepcopy(self.traits(a)),base_traits=dict(vars(self.config.species[a.species]),lifespan=self.config.max_age));self.final_records.append(self.dead[a.id]);self.trait_cache.pop(a.id,None)
        if len(self.dead)>2000:self.dead.pop(next(iter(self.dead)))
    def step(self,actions):
        c=self.config;ids=list(self.agents);before={i:self.agents[i] for i in ids}
        rewards={i:c.rewards[a.species].survival for i,a in before.items()}
        previous=[sum(a.species==s for a in self.agents.values()) for s in (0,1)]
        occupied={(a.x,a.y):i for i,a in self.agents.items()};self.rng.shuffle(ids)
        for offset,i in enumerate(ids):
            if i not in self.agents:continue
            self._event_step=self.transitions+offset+1
            a=self.agents[i];s=c.species[a.species];t=self.traits(a);st=self.stats[a.species];r=c.rewards[a.species]
            action=int(actions.get(i,5))
            if action not in range(7):raise ValueError('行動が不正です')
            a.current_action=ACTIONS[action];a.recent_actions=(a.recent_actions+[a.current_action])[-24:];st['actions'][action]+=1
            a.age+=1;a.cooldown=max(0,a.cooldown-1)
            multiplier=t.get('consumption_multiplier',1.)
            cost=max(0,t['base_cost']-(t['rest_reduction'] if action==5 else 0))*multiplier
            if action==0:cost+=t['action_cost']*multiplier
            if action==4:cost+=t['attack_cost']*multiplier
            a.energy-=cost;st['energy_spent']+=cost
            dx,dy=DIRECTIONS[a.heading];tx,ty=a.x+dx,a.y+dy
            def valid(x,y):return 0<=x<c.width and 0<=y<c.height and not self.obstacles[y,x]
            if action==0:
                a.move_credit=min(4,a.move_credit+t['speed']);moves=int(a.move_credit+1e-9);a.move_credit=max(0,a.move_credit-moves)
                for _ in range(moves):
                    x,y=a.x+dx,a.y+dy
                    if not valid(x,y) or (x,y) in occupied:break
                    occupied.pop((a.x,a.y),None);a.x,a.y=x,y;occupied[(x,y)]=i
            elif action in (1,2):a.heading=(a.heading+(-1 if action==1 else 1))%4
            elif action==3:
                st['food_attempts']+=1
                if a.species==0:
                    for x,y in [(a.x,a.y),(tx,ty)]:
                        if valid(x,y) and self.food[y,x] and a.energy<t['max_energy']*.9:
                            gain=max(0,min(t['recovery'],t['max_energy']-a.energy));a.energy+=gain;self.food[y,x]=False
                            rewards[i]+=r.food*gain/max(1,t['recovery']);self.counts['food_consumed']+=1
                            st['food_success']+=1;st['energy_gained']+=gain;a.meals+=1;break
            elif action==4:
                st['attack_attempts']+=1
                v=self.agents.get(occupied.get((tx,ty))) if valid(tx,ty) else None
                if a.species==1 and v is not None and v.species==0:
                    damage=min(v.health,t['attack']);v.health-=damage;st['attack_hits']+=1
                    # Paid only on real, irreversible damage; victims never heal automatically.
                    rewards[i]+=r.damage*damage/max(1,self.traits(v)['max_health'])
                    if v.health<=0:
                        gain=max(0,min(t['recovery'],t['max_energy']-a.energy));a.energy+=gain
                        rewards[i]+=r.kill*gain/max(1,t['recovery']);st['energy_gained']+=gain;st['kills']+=1;a.kills+=1
                        self.counts['kills']+=1
                        if v.id in rewards:rewards[v.id]+=c.rewards[0].death
                        self._death(v,occupied,'predation')
            elif action==6:
                st['birth_attempts']+=1
                if len(self.agents)>=c.max_population:st['birth_blocked_cap']+=1
                if t['reproduction'] and a.age>=t['birth_age'] and a.energy>=t['birth_energy'] and a.cooldown==0 and len(self.agents)<c.max_population and (t['fertility']>=1 or self.rng.random()<t['fertility']):
                    choices=[(a.x+x,a.y+y) for x,y in DIRECTIONS];self.rng.shuffle(choices)
                    for x,y in choices:
                        if valid(x,y) and (x,y) not in occupied:
                            child=self._birth(a.species,x,y,a.generation+1,t['child_energy'],a.policy_group,a.overrides,parent=a)
                            occupied[(x,y)]=child;a.energy-=t['birth_cost'];st['energy_spent']+=t['birth_cost'];a.cooldown=t['birth_interval']
                            rewards[i]+=r.birth;st['births']+=1;a.births+=1;self.counts['births']+=1;break
            a.path=(a.path+[[a.x,a.y]])[-128:]
            if a.energy<=0:a.health-=8;a.energy=0
            if a.health<=0 or a.age>=t['lifespan']:
                rewards[i]+=r.death;self._death(a,occupied,'starvation' if a.energy<=0 else 'other')
        for i,a in before.items():
            a.total_reward+=rewards[i];self.stats[a.species]['reward_sum']+=rewards[i];self.stats[a.species]['steps']+=1
            if i in self.dead:self.dead[i]['total_reward']=a.total_reward
        self.food|=(self.rng.random(self.food.shape)<c.food_rate)&~self.obstacles;self._cap_food()
        self.tick+=1;self.transitions+=len(rewards);self.reward_sum+=sum(rewards.values())
        for s,n in enumerate(previous):
            if n and not any(a.species==s for a in self.agents.values()):self.events.append(dict(tick=self.tick,kind='extinction',species=s))
        return self.observe(),rewards,{i:i not in self.agents for i in rewards},self.metrics()
    def metrics(self):
        species=[]
        for s in (0,1):
            alive=[a for a in self.agents.values() if a.species==s];st=copy.deepcopy(self.stats[s]);n=len(alive)
            mean=lambda k:sum(getattr(a,k) for a in alive)/max(1,n)
            st.update(population=n,mean_lifetime=st['death_age_sum']/max(1,st['deaths']),mean_age=mean('age'),mean_health=mean('health'),mean_energy=mean('energy'),mean_reward=st['reward_sum']/max(1,st['steps']),food_success_rate=st['food_success']/max(1,st['food_attempts']),attack_success_rate=st['attack_hits']/max(1,st['attack_attempts']),kill_rate=st['kills']/max(1,st['attack_attempts']),generation=max([a.generation for a in alive],default=0))
            species.append(st)
        return dict(tick=self.tick,population=[x['population'] for x in species],species=species,mean_lifetime=self.counts['death_age_sum']/max(1,self.counts['deaths']),mean_alive_age=sum(a.age for a in self.agents.values())/max(1,len(self.agents)),mean_reward=self.reward_sum/max(1,self.transitions),transitions=self.transitions,**self.counts)
    def snapshot(self):
        return dict(config=asdict(self.config),agents=[dict(asdict(a),traits=self.traits(a)) for a in self.agents.values()],food=np.argwhere(self.food).tolist(),obstacles=np.argwhere(self.obstacles).tolist(),metrics=self.metrics())
    def state_dict(self):
        return copy.deepcopy(dict(config=asdict(self.config),agents=self.agents,next_id=self.next_id,food=self.food,obstacles=self.obstacles,tick=self.tick,counts=self.counts,reward_sum=self.reward_sum,transitions=self.transitions,rng=self.rng.bit_generator.state,stats=self.stats,dead=self.dead,events=list(self.events),genetics_rng=self.genetics_rng.bit_generator.state,evolution_stats=self.evolution_stats,lineages=self.lineages,extinct_lineages=list(self.extinct_lineages),extinct_lineage_count=self.extinct_lineage_count))
    def load_state_dict(self,state):
        s=copy.deepcopy(state);cfg=s.pop('config');cfg.setdefault('food_max',cfg.get('width',40)*cfg.get('height',30));self.config=Config(**cfg);rng=s.pop('rng');self.__dict__.update(s)
        self.rng=np.random.default_rng();self.rng.bit_generator.state=rng
        self.final_records=deque(maxlen=16000)
        self.stats=s.get('stats',[self.empty_stats(),self.empty_stats()]);self.dead=s.get('dead',{});self.events=deque(s.get('events',[]),maxlen=1000)
        for i,old in list(self.agents.items()):
            # Dataclass defaults on legacy instances can mask missing instance attributes.
            d=vars(old);base={f.name:d[f.name] for f in fields(Individual) if f.name in d}
            base.setdefault('policy_group',old.species);self.agents[i]=Individual(**base)
        self.trait_cache={};self.gene_revision=0;self._dna_metrics_cache=None;self.genetic_records=deque(maxlen=16000)
        self.genetics_rng=np.random.default_rng(self.config.seed ^ 0x47454E45)
        if 'genetics_rng' in s:self.genetics_rng.bit_generator.state=s['genetics_rng']
        self.evolution_stats=s.get('evolution_stats',[dict(events=0,marked=0),dict(events=0,marked=0)])
        self.lineages=s.get('lineages',{});self.extinct_lineages=deque(s.get('extinct_lineages',[]),maxlen=100);self.extinct_lineage_count=s.get('extinct_lineage_count',0)
        for a in self.agents.values():
            if not a.genes:
                a.birth_tick=max(0,self.tick-a.age);self.initialize_genome(a,None)
            else:
                if not a.birth_expression:a.birth_expression=copy.deepcopy(a.birth_genes)
                self.genetic_records.append(dict(kind='pedigree',individual=self.pedigree_record(a)))
    def configure(self,patch):
        if NEW_ONLY.intersection(patch):raise ValueError('幅・高さ・初期数・比率・障害物密度・シードは新規実験で変更してください')
        d=asdict(self.config);d.update(patch);candidate=Config(**d)
        if candidate.max_population<len(self.agents):raise ValueError('上限は現在個体数以上が必要です')
        self.validate_evolution(candidate.evolution)
        self.config=candidate;self.trait_cache.clear();self.gene_revision+=1
        for a in self.agents.values():
            t=self.traits(a);a.energy=min(a.energy,t['max_energy']);a.health=min(a.health,t['max_health'])
        self._cap_food()
    def intervene(self,data):
        kind=data['kind'];c=self.config
        area=data.get('area',[0,0,c.width-1,c.height-1])
        if len(area)!=4 or any(not isinstance(x,int) for x in area):raise ValueError('範囲は整数4要素')
        x1,y1,x2,y2=area;x1,x2=sorted((x1,x2));y1,y2=sorted((y1,y2))
        if not (0<=x1<=x2<c.width and 0<=y1<=y2<c.height):raise ValueError('範囲がフィールド外です')
        cells=[(x,y) for y in range(y1,y2+1) for x in range(x1,x2+1)];occupied={(a.x,a.y):i for i,a in self.agents.items()}
        if kind=='add':
            species=data.get('species',0);count=data.get('count',1);group=data.get('policy','trained');over=copy.deepcopy(data.get('traits',{}))
            if species not in (0,1) or group not in ('trained','untrained') or not isinstance(count,int) or not 1<=count<=1000:raise ValueError('種族・方策・個体数が不正です')
            self.validate_overrides(species,over)
            free=[p for p in cells if p not in occupied and not self.obstacles[p[1],p[0]]]
            if len(free)<count or len(self.agents)+count>c.max_population:raise ValueError('空きセルまたは個体数上限が不足しています。操作は未適用です')
            self.rng.shuffle(free)
            energy=data.get('energy',65.);health=data.get('health',c.species[species].max_health)
            if not isinstance(energy,(int,float)) or not np.isfinite(energy) or energy<0 or not isinstance(health,(int,float)) or not np.isfinite(health) or health<=0:raise ValueError('体力・エネルギーが不正です')
            ids=[self._birth(species,x,y,energy=energy,health=health,group=species+(2 if group=='untrained' else 0),overrides=over) for x,y in free[:count]]
            return dict(affected=count,ids=ids)
        if kind in ('edit','delete'):
            ids=data.get('ids')
            targets=[a for a in self.agents.values() if (a.id in ids if ids is not None else x1<=a.x<=x2 and y1<=a.y<=y2)]
            if not targets:raise ValueError('対象個体が存在しません')
            if kind=='edit':
                over=data.get('traits',{})
                for a in targets:self.validate_overrides(a.species,dict(a.overrides,**over))
                for key in ('energy','health'):
                    if key in data and (not isinstance(data[key],(int,float)) or not np.isfinite(data[key]) or data[key]<0):raise ValueError('体力・エネルギーが不正です')
                for a in targets:
                    a.overrides.update(over);self.trait_cache.pop(a.id,None);t=self.traits(a)
                    a.energy=min(data.get('energy',a.energy),t['max_energy']);a.health=min(data.get('health',a.health),t['max_health'])
            else:
                for a in targets:self._death(a,occupied,'experimenter')
            return dict(affected=len(targets))
        if kind not in ('food_add','food_remove','obstacle_add','obstacle_remove'):raise ValueError('不明な介入')
        changed=0
        for x,y in cells:
            if kind=='food_add' and not self.obstacles[y,x] and not self.food[y,x] and np.count_nonzero(self.food)<c.food_max:self.food[y,x]=True;changed+=1
            elif kind=='food_remove' and self.food[y,x]:self.food[y,x]=False;changed+=1
            elif kind=='obstacle_add' and (x,y) not in occupied and not self.obstacles[y,x]:self.obstacles[y,x]=True;self.food[y,x]=False;changed+=1
            elif kind=='obstacle_remove' and self.obstacles[y,x]:self.obstacles[y,x]=False;changed+=1
        return dict(affected=changed)
    def validate_overrides(self,species,over):
        allowed=set(asdict(self.config.species[species]))|{'consumption_multiplier'}
        if set(over)-allowed:raise ValueError('不明な能力値')
        d=asdict(self.config);d['species'][species].update({k:v for k,v in over.items() if k!='consumption_multiplier'});Config(**d)
        m=over.get('consumption_multiplier',1.)
        if not isinstance(m,(int,float)) or not np.isfinite(m) or not 0<=m<=10:raise ValueError('消費倍率は0～10')

    def pedigree_record(self,a):
        return dict(id=a.id,parent_id=a.parent_id,lineage_id=a.lineage_id,species=a.species,generation=a.generation,birth_tick=a.birth_tick,birth_genes=copy.deepcopy(a.birth_genes),birth_expression=copy.deepcopy(a.birth_expression),mutated=bool(a.mutations),carrier=a.mutation_carrier)

    def mark_mutation(self,a,changes,source,heritable):
        if not changes:return
        self.gene_revision+=1
        if not a.mutation_carrier:self.evolution_stats[a.species]['marked']+=1
        a.mutation_carrier=True;self.evolution_stats[a.species]['events']+=1
        record=dict(kind='mutation',tick=self.tick,learning_steps=getattr(self,'_event_step',self.transitions) if source=='natural' else self.transitions,individual_id=a.id,species=a.species,generation=a.generation,lineage_id=a.lineage_id,changes=copy.deepcopy(changes),source=source,heritable=heritable)
        a.mutations=(a.mutations+[record])[-16:];self.genetic_records.append(record)

    def initialize_genome(self,a,parent):
        self.gene_revision+=1
        settings=self.config.evolution.species[a.species]
        a.genes=copy.deepcopy(parent.genes) if parent else initial_genes(self.config.evolution,a.species)
        a.founder_genes=copy.deepcopy(parent.founder_genes) if parent else copy.deepcopy(a.genes)
        a.parent_id=parent.id if parent else None;a.lineage_id=parent.lineage_id if parent else a.id
        if parent and self.config.evolution.allows('natural') and self.genetics_rng.random()<settings.birth_probability:
            changes=mutation_changes(a.genes,settings,self.genetics_rng)
            if settings.heritable:a.genes.update({k:v['after'] for k,v in changes.items()})
            else:a.temporary_genes.update({k:v['after'] for k,v in changes.items()})
            self.mark_mutation(a,changes,'natural',settings.heritable)
        a.birth_genes=copy.deepcopy(a.genes);a.birth_expression=copy.deepcopy(expressed(a))
        if not a.mutation_carrier and any(a.birth_expression[k]!=a.founder_genes[k] for k in GENES):
            a.mutation_carrier=True;self.evolution_stats[a.species]['marked']+=1
        if a.lineage_id not in self.lineages:self.lineages[a.lineage_id]=dict(lineage_id=a.lineage_id,species=a.species,alive=0,born=0)
        self.lineages[a.lineage_id]['alive']+=1;self.lineages[a.lineage_id]['born']+=1
        self.genetic_records.append(dict(kind='pedigree',individual=self.pedigree_record(a)))

    def genetics_metrics(self):
        key=(self.tick,self.gene_revision)
        if self._dna_metrics_cache is None or self._dna_metrics_cache[0]!=key:self._dna_metrics_cache=(key,distribution(self))
        return self._dna_metrics_cache[1]

    def validate_evolution(self,candidate):
        for a in self.agents.values():
            for k,v in list(a.genes.items())+list(a.temporary_genes.items()):
                g=candidate.species[a.species].genes[k]
                if not g.minimum<=v<=g.maximum:raise ValueError(f'個体{a.id}の{k}={v}が新しい範囲外です。既存遺伝子を維持するため設定を取り消しました')
        return candidate

    def genome_targets(self,operation):
        target=operation.get('target','selected')
        if target=='selected':
            ids=operation.get('ids',[])
            if not isinstance(ids,list):raise ValueError('個体IDは配列が必要です')
            agents=[a for a in self.agents.values() if a.id in ids]
        elif target=='species':agents=[a for a in self.agents.values() if a.species==operation.get('species')]
        elif target=='area':
            area=operation.get('area',[])
            if len(area)!=4 or any(type(v)!=int for v in area):raise ValueError('範囲は4整数')
            x1,y1,x2,y2=area;x1,x2=sorted((x1,x2));y1,y2=sorted((y1,y2))
            if not 0<=x1<=x2<self.config.width or not 0<=y1<=y2<self.config.height:raise ValueError('遺伝子操作範囲がフィールド外です')
            agents=[a for a in self.agents.values() if x1<=a.x<=x2 and y1<=a.y<=y2]
        else:raise ValueError('対象は選択ID・種族・範囲から指定してください')
        if not agents:raise ValueError('生存する対象個体がありません')
        return agents

    def plan_genome_edit(self,operation):
        if not self.config.evolution.allows('manual'):raise ValueError('手動変異が無効です。進化/併用実験かつ手動/自動＋手動に切り替えてください')
        agents=self.genome_targets(operation);method=operation.get('method','random');heritable=operation.get('heritable',True)
        if type(heritable)!=bool:raise ValueError('継承設定は真偽値')
        rng=copy.deepcopy(self.genetics_rng);rows=[]
        for a in agents:
            settings=self.config.evolution.species[a.species];before=expressed(a)
            if method in ('set','paste','reset'):
                values=initial_genes(self.config.evolution,a.species) if method=='reset' else operation.get('values',{})
                if not values or set(values)-set(GENES):raise ValueError('遺伝子名または指定値が不正です')
                for k,v in values.items():
                    g=settings.genes[k]
                    if isinstance(v,bool) or not isinstance(v,(int,float)) or not np.isfinite(v) or not g.minimum<=v<=g.maximum:raise ValueError(f'{k}が許容範囲外です')
                changes={k:dict(before=before[k],after=float(v),large=False) for k,v in values.items() if v!=before[k] or (heritable and v!=a.genes[k])}
            else:
                changes=mutation_changes(before,settings,rng,operation.get('genes'),operation.get('amount'),method)
            clear=[k for k in values if k in a.temporary_genes] if method in ('set','paste','reset') and heritable else []
            rows.append(dict(id=a.id,before=copy.deepcopy(a.genes),temporary=copy.deepcopy(a.temporary_genes),changes=changes,clear=clear))
        return dict(operation=copy.deepcopy(operation),rows=rows,heritable=heritable,rng_before=digest(self.genetics_rng.bit_generator.state),rng_after=rng.bit_generator.state)

    def apply_genome_plan(self,plan):
        if not self.config.evolution.allows('manual'):raise ValueError('手動変異が無効になりました')
        if digest(self.genetics_rng.bit_generator.state)!=plan['rng_before']:raise ValueError('自然変異により乱数状態が進みました。再プレビューしてください')
        for row in plan['rows']:
            a=self.agents.get(row['id'])
            if a is None or a.genes!=row['before'] or a.temporary_genes!=row['temporary']:raise ValueError('対象個体が死亡または変更されました。再プレビューしてください')
        for row in plan['rows']:
            a=self.agents[row['id']]
            for k in row.get('clear',[]):a.temporary_genes.pop(k,None)
            for k,v in row['changes'].items():
                if plan['heritable']:a.genes[k]=v['after'];a.temporary_genes.pop(k,None)
                else:a.temporary_genes[k]=v['after']
            self.mark_mutation(a,row['changes'],'manual',plan['heritable']);self.trait_cache.pop(a.id,None)
            t=self.traits(a);a.health=min(a.health,t['max_health']);a.energy=min(a.energy,t['max_energy'])
        self.genetics_rng.bit_generator.state=plan['rng_after']
        return dict(targets=len(plan['rows']),changed=sum(bool(r['changes']) for r in plan['rows']))
