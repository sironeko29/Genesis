import csv
import json
import time
from dataclasses import asdict
from pathlib import Path
import numpy as np
import torch
from .environment import Ecosystem, Config
from .learning import Trainer

@torch.no_grad()
def evaluate(trainer, seeds=(101,202,303), ticks=500):
    results=[]
    original = trainer.env
    for mode in ('random','untrained','trained'):
        for seed in seeds:
            cfg = asdict(original.config)
            cfg['seed'] = seed
            env = Ecosystem(Config(**cfg))
            rng = np.random.default_rng(seed+10000)
            torch.manual_seed(seed+20000)
            if mode == 'untrained':
                other = Trainer(Config(**cfg),seed=42)
                torch.manual_seed(seed+20000)
            learner = other if mode=='untrained' else trainer
            learner.env = env
            species_reward = [0.,0.]
            lifetimes = [[],[]]
            started = time.perf_counter()
            for _ in range(ticks):
                if not env.agents: break
                obs = env.observe()
                before = {i:(a.species,a.age) for i,a in env.agents.items()}
                actions = {i:int(rng.integers(7)) for i in obs} if mode=='random' else learner.act(obs)[0]
                _,rewards,dead,_ = env.step(actions)
                for i,r in rewards.items():
                    s,age = before[i]
                    species_reward[s] += r
                    if dead[i]: lifetimes[s].append(age+1)
            for a in env.agents.values(): lifetimes[a.species].append(a.age)
            results.append(dict(mode=mode,seed=seed,**env.metrics(),species_reward=species_reward,
                restricted_lifetime=[float(np.mean(x)) if x else 0 for x in lifetimes],
                elapsed_seconds=time.perf_counter()-started))
    trainer.env = original
    return results

def export_results(rows,path):
    path=Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    path.with_suffix('.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    if rows:
        with path.with_suffix('.csv').open('w',newline='',encoding='utf-8') as f:
            w=csv.DictWriter(f,fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows({k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
