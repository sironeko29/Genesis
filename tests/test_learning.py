import numpy as np
import torch
from genesis.environment import Config
from genesis.learning import Trainer

def test_ppo_updates_both_policies_and_exact_resume(tmp_path):
    t=Trainer(Config(initial_population=20))
    before=[[p.detach().clone() for p in net.parameters()] for net in t.policies]
    report=t.train_block(12)
    assert set(report)=={'0','1'}
    for s in (0,1):
        assert any(not torch.equal(a,b) for a,b in zip(before[s],t.policies[s].parameters()))
        assert np.isfinite(report[str(s)]['loss'])
    path=tmp_path/'checkpoint.pt'
    t.save(path)
    t.train_block(8)
    expected=t.env.snapshot()
    params=[[p.detach().clone() for p in net.parameters()] for net in t.policies]
    restored=Trainer();restored.load(path);restored.train_block(8)
    assert restored.env.snapshot()==expected
    for s in (0,1):
        for a,b in zip(params[s],restored.policies[s].parameters()): assert torch.equal(a,b)

def test_extinction_rollout_and_new_episode():
    t=Trainer(Config(initial_population=4,max_age=10))
    t.train_block(25)
    assert t.episodes==0 and t.updates==1 and not t.env.agents
