from dataclasses import dataclass,field,asdict,fields
import copy,math
from .genetics import EvolutionConfig

@dataclass
class SpeciesConfig:
    speed: float = 1.
    max_health: float = 100.
    max_energy: float = 100.
    base_cost: float = .35
    action_cost: float = .12
    attack_cost: float = .25
    recovery: float = 22.
    vision: int = 3
    attack: float = 40.
    reproduction: bool = True
    birth_age: int = 60
    birth_energy: float = 80.
    birth_cost: float = 40.
    birth_interval: int = 80
    child_energy: float = 30.
    rest_reduction: float = .08

@dataclass
class RewardConfig:
    survival: float = .002
    food: float = 1.
    kill: float = 2.
    damage: float = 0.
    birth: float = 1.5
    death: float = -1.

@dataclass
class Config:
    seed:int=42
    width:int=40
    height:int=30
    initial_population:int=100
    predator_fraction:float=.2
    max_population:int=200
    vision:int=3  # Legacy field, actual radius is per species/individual.
    food_rate:float=.012
    food_max:int=1200
    obstacle_fraction:float=.06
    max_age:int=1500
    evolution:EvolutionConfig=field(default_factory=EvolutionConfig)
    species:list=field(default_factory=lambda:[SpeciesConfig(),SpeciesConfig(base_cost=.45,recovery=50)])
    rewards:list=field(default_factory=lambda:[RewardConfig(),RewardConfig()])
    def __post_init__(self):
        self.evolution=EvolutionConfig(**self.evolution) if isinstance(self.evolution,dict) else copy.deepcopy(self.evolution)
        self.species=[SpeciesConfig(**s) if isinstance(s,dict) else copy.deepcopy(s) for s in self.species]
        self.rewards=[RewardConfig(**s) if isinstance(s,dict) else copy.deepcopy(s) for s in self.rewards]
        if len(self.species)!=2 or len(self.rewards)!=2: raise ValueError('種族は2種類に限定されます')
        for k in ('seed','width','height','initial_population','max_population','food_max','max_age'):
            v=getattr(self,k)
            if isinstance(v,bool) or not isinstance(v,int): raise ValueError(k+' は整数が必要です')
        if not 0<=self.seed<2**32: raise ValueError('シードは0～4294967295')
        if not 12<=self.width<=100 or not 12<=self.height<=100: raise ValueError('辺の長さは12～100')
        if not 0<=self.initial_population<=self.max_population<=1000 or self.max_population<2: raise ValueError('初期数≦最大数、最大数2～1000')
        if not 0<=self.predator_fraction<=1 or not 0<=self.food_rate<=.2 or not 0<=self.obstacle_fraction<=.3: raise ValueError('比率が範囲外です')
        if not 0<=self.food_max<=self.width*self.height or self.max_age<10: raise ValueError('食料上限・寿命が不正です')
        if self.initial_population>self.width*self.height*(1-self.obstacle_fraction): raise ValueError('初期個体数がフィールド容量を超えています')
        for s in self.species:
            for f in fields(s):
                v=getattr(s,f.name)
                if not isinstance(v,(int,float,bool)) or not math.isfinite(v) or v<0: raise ValueError('能力値は有限の非負数')
            if not .1<=s.speed<=4 or not 0<=s.vision<=8 or int(s.vision)!=s.vision: raise ValueError('速度0.1～4、視界0～8整数')
            if not 1<=s.max_health<=10000 or not 1<=s.max_energy<=10000: raise ValueError('最大体力・エネルギーは1～10000')
            if s.birth_cost<s.child_energy or s.birth_energy<s.birth_cost or s.birth_energy>s.max_energy: raise ValueError('繁殖は 子エネルギー≦消費≦条件≦最大エネルギー')
            if s.rest_reduction>s.base_cost: raise ValueError('休息軽減は基礎消費以下')
        for r in self.rewards:
            if any(not isinstance(v,(int,float)) or not math.isfinite(v) or abs(v)>100 for v in asdict(r).values()): raise ValueError('報酬は有限の±100以内')

NEW_ONLY={'width','height','initial_population','predator_fraction','obstacle_fraction','seed','vision'}

def preset(name='A'):
    c=Config()
    if name in ('B','D'):
        p=c.species[1]
        p.base_cost=.22;p.attack_cost=.1;p.recovery=65;p.attack=60
        p.birth_energy=65;p.birth_cost=35;p.birth_interval=60
    if name in ('C','D'):
        c.rewards[1].damage=.35;c.rewards[1].kill=3;c.rewards[1].birth=2
    if name not in ('A','B','C','D'): raise ValueError('不明なプリセット')
    c.__post_init__()
    return c
