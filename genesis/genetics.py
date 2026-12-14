"""Genotypes, mutation proposals and phenotype costs. Independent of NN weights."""
from dataclasses import dataclass,field,asdict
import copy,math,json,hashlib
import numpy as np

GENES=('speed','max_health','max_energy','base_cost','action_cost','vision','attack','recovery','reproduction','birth_interval','lifespan')
LOWER_BETTER={'base_cost','action_cost','birth_interval'}
BODY_SCALE=(4,10000,10000,10,10,8,1000,1000,4,10000,100000)
OBS_SIZE=204+2*len(GENES)

def finite(v):return isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v)
@dataclass
class GeneSpec:
    initial:float=1.
    minimum:float=.5
    maximum:float=1.5
    probability:float=.25
    max_delta:float=.08
    enabled:bool=True
@dataclass
class MutationConfig:
    birth_probability:float=.05
    max_genes:int=2
    strengthening_ratio:float=.5
    large_probability:float=.02
    large_scale:float=5.
    heritable:bool=True
    genes:dict=field(default_factory=lambda:{k:GeneSpec() for k in GENES})
    def __post_init__(self):
        self.genes={k:GeneSpec(**v) if isinstance(v,dict) else copy.deepcopy(v) for k,v in self.genes.items()}
        if set(self.genes)!=set(GENES):raise ValueError('遺伝子の種類が一致しません')
        for v in (self.birth_probability,self.strengthening_ratio,self.large_probability):
            if not finite(v) or not 0<=v<=1:raise ValueError('確率・方向比率は0～1')
        if type(self.max_genes)!=int or not 1<=self.max_genes<=len(GENES) or not finite(self.large_scale) or not 1<=self.large_scale<=20:raise ValueError('変異数/大規模変異倍率が範囲外です')
        if type(self.heritable)!=bool:raise ValueError('継承設定は真偽値')
        for g in self.genes.values():
            if not all(finite(v) for v in (g.initial,g.minimum,g.maximum,g.probability,g.max_delta)):raise ValueError('遺伝子設定は有限数が必要です')
            if not .25<=g.minimum<=g.initial<=g.maximum<=4 or not 0<=g.probability<=1 or not 0<=g.max_delta<=2:raise ValueError('遺伝子範囲0.25～4、初期値は範囲内、確率0～1、変動幅0～2')
            if type(g.enabled)!=bool:raise ValueError('対象遺伝子の有効値は真偽値')
@dataclass
class Tradeoff:
    enabled:bool=True
    coefficient:float=.05
@dataclass
class EvolutionConfig:
    mutation_mode:str='off'
    experiment_mode:str='rl'
    species:list=field(default_factory=lambda:[MutationConfig(),MutationConfig()])
    tradeoffs:dict=field(default_factory=lambda:{k:Tradeoff(coefficient=v) for k,v in dict(speed=.06,attack=.08,vision=.015,reproduction=.1,max_health=.04).items()})
    def __post_init__(self):
        if self.mutation_mode not in ('off','manual','auto','both') or self.experiment_mode not in ('rl','evolution','both','observe'):raise ValueError('突然変異/実験モードが不正です')
        self.species=[MutationConfig(**v) if isinstance(v,dict) else copy.deepcopy(v) for v in self.species]
        if len(self.species)!=2:raise ValueError('遺伝子設定は2種族分が必要です')
        if set(self.tradeoffs)!={'speed','attack','vision','reproduction','max_health'}:raise ValueError('トレードオフの種類が不正です')
        self.tradeoffs={k:Tradeoff(**v) if isinstance(v,dict) else copy.deepcopy(v) for k,v in self.tradeoffs.items()}
        for v in self.tradeoffs.values():
            if type(v.enabled)!=bool or not finite(v.coefficient) or not 0<=v.coefficient<=10:raise ValueError('コスト係数は0～10、有効設定は真偽値')
    def allows(self,source):
        return self.experiment_mode in ('evolution','both') and self.mutation_mode in (('auto','both') if source=='natural' else ('manual','both'))
    @property
    def learning(self):return self.experiment_mode in ('rl','both')

def initial_genes(config,species):return {k:float(g.initial) for k,g in config.species[species].genes.items()}
def expressed(a):return dict(a.genes,**a.temporary_genes)

def phenotype(base,a,config,max_age):
    d=dict(base);g=expressed(a)
    if not g:g=initial_genes(config,a.species)
    for k in ('speed','max_health','max_energy','base_cost','action_cost','vision','attack','recovery','birth_interval'):d[k]*=g[k]
    d['attack_cost']*=g['action_cost']
    d['lifespan']=max(1,int(round(max_age*g['lifespan'])))
    d['fertility']=g['reproduction']
    d['birth_age']=base['birth_age']/g['reproduction']
    d['birth_energy']=max(base['birth_cost'],base['birth_energy']/g['reproduction'])
    d['speed']=min(4,max(.1,d['speed']));d['vision']=int(min(8,max(0,round(d['vision']))))
    d['max_health']=min(10000,max(1,d['max_health']));d['max_energy']=min(10000,max(1,d['max_energy']))
    d['birth_interval']=max(1,round(d['birth_interval']))
    def extra(k):
        t=config.tradeoffs[k]
        return max(0,g[k]-1)*t.coefficient if t.enabled else 0.
    d['action_cost']+=extra('speed');d['attack_cost']+=extra('attack')
    d['base_cost']+=extra('vision')+extra('max_health')
    d['birth_cost']*=1+extra('reproduction')
    d['birth_energy']=max(d['birth_cost'],d['birth_energy'])
    # Bounds never create free energy or an infant with more energy than its parent spent.
    d['child_energy']=min(d['child_energy'],d['birth_cost'])
    return d

def mutation_changes(values,settings,rng,targets=None,amount=None,method='random'):
    keys=list(targets) if targets is not None else [k for k,g in settings.genes.items() if g.enabled]
    if not keys or any(k not in GENES for k in keys):raise ValueError('変異対象の遺伝子を選択してください')
    if amount is not None and (not finite(amount) or not 0<=amount<=2):raise ValueError('手動変動幅は0～2')
    if method not in ('random','strengthen','weaken'):raise ValueError('変異方法が不正です')
    rng.shuffle(keys);changes={}
    for k in keys:
        spec=settings.genes[k]
        if targets is None and (not spec.enabled or rng.random()>spec.probability):continue
        width=spec.max_delta if amount is None else amount
        large=rng.random()<settings.large_probability
        size=float(rng.uniform(.5,1) if large else min(1,abs(rng.normal(0,1/3))))*width*(settings.large_scale if large else 1)
        stronger=(rng.random()<settings.strengthening_ratio) if method=='random' else method=='strengthen'
        sign=(-1 if k in LOWER_BETTER else 1)*(1 if stronger else -1)
        value=float(np.clip(values[k]+sign*size,spec.minimum,spec.maximum))
        if value!=values[k]:changes[k]=dict(before=values[k],after=value,large=large)
        if len(changes)>=settings.max_genes:break
    return changes

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True).encode()).hexdigest()

def distribution(env):
    out=[]
    for s in (0,1):
        alive=[a for a in env.agents.values() if a.species==s]
        genes={};diversity=[]
        for k in GENES:
            vals=np.array([a.genes[k] for a in alive],dtype=float);sp=env.config.evolution.species[s].genes[k]
            low=min(sp.minimum,float(vals.min())) if len(vals) else sp.minimum;high=max(sp.maximum,float(vals.max())) if len(vals) else sp.maximum
            hist,edges=np.histogram(vals,bins=10,range=(low,high if high>low else low+1e-6))
            genes[k]=dict(mean=float(vals.mean()) if len(vals) else None,minimum=float(vals.min()) if len(vals) else None,maximum=float(vals.max()) if len(vals) else None,histogram=hist.tolist(),edges=edges.tolist())
            diversity.append(float(vals.std())/max(1e-9,sp.maximum-sp.minimum) if len(vals) else 0.)
        generations=[]
        for gen in sorted({a.generation for a in alive})[-100:]:
            group=[a for a in alive if a.generation==gen]
            generations.append(dict(generation=gen,count=len(group),genes={k:sum(a.genes[k] for a in group)/len(group) for k in GENES}))
        stat=env.evolution_stats[s]
        out.append(dict(genes=genes,generations=generations,diversity=float(np.mean(diversity)),mutation_events=stat['events'],mutated_individuals=stat['marked'],mutant_alive=sum(a.mutation_carrier for a in alive),mutant_survival=sum(a.mutation_carrier for a in alive)/max(1,stat['marked']),birth_success_rate=env.stats[s]['births']/max(1,env.stats[s]['birth_attempts'])))
    return dict(species=out,lineages=[dict(v) for v in env.lineages.values()],extinct_lineages=list(env.extinct_lineages),extinct_lineage_count=env.extinct_lineage_count)
