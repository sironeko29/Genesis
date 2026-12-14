import copy,json,time
from dataclasses import asdict
import pytest,numpy as np,torch
from genesis.environment import Ecosystem,Config
from genesis.config import preset
from genesis.learning import Trainer
from genesis.runtime import Session

def test_interventions_atomic_and_abilities():
    e=Ecosystem(Config(initial_population=0,max_population=20,obstacle_fraction=0))
    e.intervene(dict(kind='add',area=[2,2,5,5],species=1,count=3,policy='untrained',energy=80,health=120,traits=dict(max_health=150,vision=8,speed=2,attack=60,consumption_multiplier=.5)))
    assert len(e.agents)==3
    assert all(a.policy_group==3 and a.health==120 for a in e.agents.values())
    assert all(e.observation_space.contains(o) for o in e.observe().values())
    before=e.snapshot()
    with pytest.raises(ValueError):e.intervene(dict(kind='add',area=[2,2,2,2],count=20))
    assert e.snapshot()==before
    i=next(iter(e.agents));e.intervene(dict(kind='edit',ids=[i],traits=dict(attack=80),energy=50))
    assert e.traits(e.agents[i])['attack']==80 and e.agents[i].energy==50
    e.intervene(dict(kind='delete',ids=[i]));assert e.dead[i]['death_cause']=='experimenter'
    e.intervene(dict(kind='obstacle_add',area=[0,0,1,1]));assert e.obstacles[:2,:2].all()
    e.intervene(dict(kind='food_add',area=[0,0,1,1]));assert not e.food[:2,:2].any()
    e.intervene(dict(kind='obstacle_remove',area=[0,0,1,1]));e.intervene(dict(kind='food_add',area=[0,0,1,1]));assert e.food[:2,:2].all()
    e.intervene(dict(kind='food_remove',area=[0,0,1,1]));assert not e.food[:2,:2].any()

def test_policy_groups_freeze_extinction_reintroduction():
    t=Trainer(Config(initial_population=10))
    pred=copy.deepcopy(t.policies[1].state_dict())
    ids=[a.id for a in t.env.agents.values() if a.species==1]
    t.env.intervene(dict(kind='delete',ids=ids));t.train_block(8)
    assert t.group_updates[1]==0 and all(torch.equal(v,t.policies[1].state_dict()[k]) for k,v in pred.items())
    t.env.intervene(dict(kind='add',species=1,count=2));t.train_block(8)
    assert t.group_updates[1]==1
    old=copy.deepcopy(t.policies[0].state_dict());t.control(0,'freeze');t.train_block(8)
    assert all(torch.equal(v,t.policies[0].state_dict()[k]) for k,v in old.items())
    t.env.intervene(dict(kind='add',species=0,count=2,policy='untrained'))
    assert all(torch.equal(v,t.policies[0].state_dict()[k]) for k,v in old.items())
    t.control(0,'resume');t.train_block(8);assert t.group_updates[2]==0
    steps,updates=t.group_steps[0],t.group_updates[0];t.control(0,'reset')
    assert t.group_steps[0]==steps and t.group_updates[0]==updates

def test_food_limit_and_live_config():
    e=Ecosystem();e.configure(dict(food_max=3,food_rate=.1));e.step({})
    assert np.count_nonzero(e.food)<=3
    with pytest.raises(ValueError):e.configure(dict(width=50))
    old=asdict(e.config)
    with pytest.raises(ValueError):e.configure(dict(species=[dict(asdict(e.config.species[0]),birth_cost=5),asdict(e.config.species[1])]))
    assert old==asdict(e.config)

def test_budget_resume_time_safety_and_branch(tmp_path):
    s=Session(tmp_path);s.handle(dict(type='limits',budget=1));s.handle(dict(type='pause',paused=False));s.advance(2)
    assert s.paused and s.stop_reason=='上限到達';steps=s.trainer.steps
    s.handle(dict(type='pause',paused=False));s.advance(2);assert s.trainer.steps>steps and s.paused
    with pytest.raises(ValueError):s.handle(dict(type='limits',budget=None,duration=None))
    s.handle(dict(type='limits',budget=None,duration=1));s.active_seconds=2;s.handle(dict(type='pause',paused=False));s.active_seconds=2;s.advance(1);assert s.paused
    s.handle(dict(type='save',name='元世界'));raw=(tmp_path/'元世界.pt').read_bytes();snapshot=s.trainer.env.snapshot();run=s.run_id
    s.handle(dict(type='branch',name='元世界'));assert s.run_id!=run and s.trainer.env.snapshot()==snapshot
    s.handle(dict(type='configure',patch=dict(food_rate=.02)));assert (tmp_path/'元世界.pt').read_bytes()==raw
    s.handle(dict(type='policy_save',name='捕食',species=1));s.handle(dict(type='policy_load',name='捕食',species=1))
    with pytest.raises(ValueError):s.handle(dict(type='preset_save',name='A'))
    s.handle(dict(type='preset_save',name='設定'));assert (tmp_path/'presets/設定.json').exists()
    s.handle(dict(type='limits',budget=100000));s.memory_limit=1;s.last_resource=0;s.handle(dict(type='pause',paused=False));s.advance(1)
    assert s.paused and '安全条件' in s.stop_reason
    events=[json.loads(x) for x in s.journal.read_text(encoding="utf-8").splitlines()]
    assert any(x.get('kind')=='environment_change' for x in events)
    assert all('time' in x and 'learning_steps' in x for x in events)

def test_v01_import_preserves_source(tmp_path, legacy_checkpoint):
    source=legacy_checkpoint(1);before=open(source,'rb').read();t=Trainer();t.load(source)
    assert t.loaded_version==1 and t.steps==300
    assert len(t.env.agents)==100 and len(t.policies)==4
    assert all(a.policy_group==a.species for a in t.env.agents.values())
    t.save(tmp_path/'converted.pt');t.train_block(2)
    assert open(source,'rb').read()==before

def test_no_resurrection():
    t=Trainer(Config(initial_population=0));t.train_block(8)
    assert not t.env.agents and t.steps==0 and t.updates==0

def test_legacy_A_environment_equivalence():
    from genesis.legacy_environment import Ecosystem as Old
    a,b=Old(),Ecosystem()
    for _ in range(80):
        acts={i:i%7 for i in a.agents};a.step(acts);b.step(acts)
        assert list(a.agents)==list(b.agents)
        assert a.counts==b.counts
        for i,x in a.agents.items():
            y=b.agents[i]
            assert (x.x,x.y,x.heading,x.age)==(y.x,y.y,y.heading,y.age)
            assert x.energy==pytest.approx(y.energy,abs=1e-10)
            assert x.health==y.health
        assert np.array_equal(a.food,b.food)

def test_full_history_and_individual_archive_api(tmp_path):
    from genesis.server import create_app
    import queue
    s=Session(tmp_path);i=next(iter(s.trainer.env.agents))
    s.handle(dict(type='intervene',operation=dict(kind='delete',ids=[i])))
    s.handle(dict(type='pause',paused=False));s.advance(2)
    class Runtime:
        directory=tmp_path
        commands=queue.Queue()
        def snapshot(self):return s.snapshot()
    client=create_app(Runtime()).test_client()
    assert client.get('/api/runs').json
    assert client.get('/api/history/'+s.run_id+'.json').json
    assert b'learning_steps' in client.get('/api/history/'+s.run_id+'.csv').data
    response=client.get('/api/individual/'+s.run_id+'/'+str(i))
    assert response.status_code==200 and response.json['death_cause']=='experimenter'
    assert client.get('/api/individual/'+s.run_id+'/99999').status_code==404
