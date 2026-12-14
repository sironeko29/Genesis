import numpy as np
from genesis.environment import Config,Ecosystem

def test_deterministic_and_local():
    a,b=Ecosystem(),Ecosystem()
    for _ in range(30):
        actions={i:i%7 for i in a.agents}
        oa,ra,da,ma=a.step(actions)
        ob,rb,db,mb=b.step(actions)
        assert ra==rb and da==db and ma==mb
        assert all(np.array_equal(oa[i],ob[i]) for i in oa)
        assert all(a.observation_space.contains(o) for o in oa.values())
    target=next(iter(a.agents.values()))
    before=a.observe()[target.id].copy()
    far=(target.x+15)%a.config.width
    a.food[target.y,far]=~a.food[target.y,far]
    assert np.array_equal(before,a.observe()[target.id])

def test_food_reward_and_rest_no_free_energy():
    e=Ecosystem(Config(initial_population=2,predator_fraction=0,food_rate=0))
    a=next(iter(e.agents.values()))
    e.food[:]=False
    e.food[a.y,a.x]=True
    _,r,_,_=e.step({a.id:3})
    assert r[a.id]>.9 and e.counts['food_consumed']==1
    _,r,_,_=e.step({a.id:3})
    assert r[a.id]==.002 and e.counts['food_consumed']==1
    old=a.energy
    for _ in range(10): e.step({a.id:5})
    assert a.energy < old

def test_birth_conservation_and_limit():
    e=Ecosystem(Config(initial_population=2,max_population=3,predator_fraction=0,obstacle_fraction=0))
    a=next(iter(e.agents.values()))
    a.age=60;a.energy=95
    energy=sum(x.energy for x in e.agents.values())
    e.step({a.id:6})
    assert len(e.agents)==3 and e.counts['births']==1
    assert sum(x.energy for x in e.agents.values()) < energy
    for a in list(e.agents.values()):a.age=100;a.energy=95;a.cooldown=0
    e.step({i:6 for i in e.agents})
    assert len(e.agents)==3

def test_state_restores_exact_trajectory():
    a=Ecosystem();a.step({i:0 for i in a.agents})
    b=Ecosystem();b.load_state_dict(a.state_dict())
    for _ in range(15):
        acts={i:i%7 for i in a.agents}
        a.step(acts);b.step(acts)
        assert a.snapshot()==b.snapshot()

def test_predation_and_death():
    e=Ecosystem(Config(initial_population=2,obstacle_fraction=0,predator_fraction=.5))
    pred=next(a for a in e.agents.values() if a.species==1)
    prey=next(a for a in e.agents.values() if a.species==0)
    pred.x,pred.y,pred.heading,pred.energy=3,3,1,30
    prey.x,prey.y,prey.health=4,3,40
    _,r,d,_=e.step({pred.id:4,prey.id:5})
    assert d[prey.id] and pred.energy>70 and r[pred.id]>1
    assert e.counts['kills']==1 and e.counts['deaths']==1
