import copy,json
from dataclasses import asdict
import numpy as np
import pytest,torch
from genesis.environment import Ecosystem,Config
from genesis.genetics import GENES,OBS_SIZE,phenotype
from genesis.config import preset
from genesis.learning import Trainer,upgrade_policy
from genesis.runtime import Session
from genesis.research_store import pedigree_page

def configured(mode='both',experiment='both'):
    c=Config(initial_population=2,obstacle_fraction=0,predator_fraction=0)
    c.evolution.mutation_mode=mode;c.evolution.experiment_mode=experiment
    return c

def make_parent(env):
    a=next(iter(env.agents.values()));a.x,a.y=5,5;a.age=100;a.energy=100
    for other in list(env.agents.values())[1:]:other.x,other.y=10,10
    return a

def test_neutral_and_effective_genes_and_observations():
    e=Ecosystem(configured());a=make_parent(e);base=e.traits(a).copy()
    plan=e.plan_genome_edit(dict(ids=[a.id],method='set',values={k:1.4 for k in GENES}))
    e.apply_genome_plan(plan);t=e.traits(a)
    for k in ('speed','max_health','max_energy','base_cost','action_cost','attack','recovery','lifespan'):assert t[k]>base[k]
    assert t['vision']==4 and t['birth_interval']==112
    assert all(e.observation_space.contains(o) for o in e.observe().values())
    assert len(e.observe()[a.id])==OBS_SIZE
    before=e.observe()[a.id].copy()
    e.apply_genome_plan(e.plan_genome_edit(dict(ids=[a.id],method='set',values=dict(speed=.6))))
    assert not np.array_equal(before[204:],e.observe()[a.id][204:])

def test_mode_gates_and_off_preserves_genes():
    for mode,manual,natural in [('off',False,False),('manual',True,False),('auto',False,True),('both',True,True)]:
        c=configured(mode);c.evolution.species[0].birth_probability=1
        for sp in c.evolution.species[0].genes.values():sp.probability=1
        e=Ecosystem(c);a=make_parent(e)
        if manual:e.apply_genome_plan(e.plan_genome_edit(dict(ids=[a.id],method='set',values=dict(speed=1.2))))
        else:
            with pytest.raises(ValueError):e.plan_genome_edit(dict(ids=[a.id]))
        saved=a.genes.copy();e.step({a.id:6});child=max(e.agents.values(),key=lambda a:a.id)
        assert child.parent_id==a.id and child.lineage_id==a.lineage_id and child.generation==1
        assert bool(child.mutations)==natural
        if not natural:assert child.genes==saved and child.genes is not a.genes
    e=Ecosystem(configured());a=make_parent(e)
    e.apply_genome_plan(e.plan_genome_edit(dict(ids=[a.id],method='set',values=dict(speed=1.3))))
    cfg=asdict(e.config.evolution);cfg['mutation_mode']='off';e.configure(dict(evolution=cfg))
    assert a.genes['speed']==1.3

def test_temporary_not_inherited_and_reset():
    e=Ecosystem(configured('manual'));a=make_parent(e)
    e.apply_genome_plan(e.plan_genome_edit(dict(ids=[a.id],method='set',values=dict(speed=1.4),heritable=False)))
    assert a.genes['speed']==1 and e.traits(a)['speed']==1.4
    e.step({a.id:6});child=max(e.agents.values(),key=lambda a:a.id)
    assert child.genes['speed']==1 and not child.temporary_genes and not child.mutation_carrier
    e.apply_genome_plan(e.plan_genome_edit(dict(ids=[a.id],method='reset')))
    assert not a.temporary_genes and a.genes['speed']==1

def test_probability_bounds_max_genes_and_tradeoffs():
    c=configured('auto');sp=c.evolution.species[0];sp.birth_probability=1;sp.max_genes=2
    for g in sp.genes.values():g.probability=1;g.max_delta=1.5
    sp.large_probability=1;sp.large_scale=10
    e=Ecosystem(c);a=make_parent(e);e.step({a.id:6});child=max(e.agents.values(),key=lambda a:a.id)
    assert len(child.mutations[0]['changes'])<=2
    assert all(.5<=v<=1.5 for v in child.genes.values())
    c=configured('manual');e=Ecosystem(c);a=make_parent(e)
    e.apply_genome_plan(e.plan_genome_edit(dict(ids=[a.id],method='set',values=dict(speed=1.5,attack=1.5,vision=1.5,max_health=1.5,reproduction=1.5))))
    charged=e.traits(a).copy();cfg=asdict(c.evolution)
    for t in cfg['tradeoffs'].values():t['enabled']=False
    e.configure(dict(evolution=cfg));free=e.traits(a)
    for k in ('base_cost','action_cost','attack_cost','birth_cost'):assert charged[k]>free[k]

def test_preview_atomic_stale_and_copy_paste_batch():
    e=Ecosystem(configured('manual'));a=make_parent(e);before=e.state_dict();rng=copy.deepcopy(e.genetics_rng.bit_generator.state)
    plan=e.plan_genome_edit(dict(target='species',species=0,method='set',values=dict(speed=1.2)))
    assert e.genetics_rng.bit_generator.state==rng and a.genes==before['agents'][a.id].genes
    e.apply_genome_plan(plan);assert all(a.genes['speed']==1.2 for a in e.agents.values())
    with pytest.raises(ValueError):e.apply_genome_plan(plan)
    snap=e.snapshot()
    with pytest.raises(ValueError):e.plan_genome_edit(dict(target='area',area=[0,0,39,29],method='set',values=dict(speed=100)))
    assert e.snapshot()==snap

def test_experiment_modes_control_real_ppo_without_reset():
    for mode,learn in [('rl',True),('evolution',False),('both',True),('observe',False)]:
        c=configured(experiment=mode);t=Trainer(c);before=copy.deepcopy(t.policies[0].state_dict());t.train_block(8)
        changed=any(not torch.equal(v,t.policies[0].state_dict()[k]) for k,v in before.items())
        assert changed==learn and bool(t.group_updates[0])==learn
        assert t.env.config.evolution.allows('manual')==(mode in ('evolution','both'))

def test_v02_model_upgrade_and_optimizer_non_destructive(tmp_path, legacy_checkpoint):
    path=legacy_checkpoint(2);raw=open(path,'rb').read();state=torch.load(path,map_location='cpu',weights_only=False)
    old=state['policies'][0];t=Trainer();t.load(path)
    new=t.policies[0].state_dict();assert new['body.0.weight'].shape[1]==OBS_SIZE
    assert torch.equal(new['body.0.weight'][:,:204],old['body.0.weight']) and torch.count_nonzero(new['body.0.weight'][:,204:])==0
    assert t.loaded_version == 2
    moments = t.optimizers[0].state[t.policies[0].body[0].weight]
    for key in ("exp_avg", "exp_avg_sq"):
        assert torch.equal(moments[key][:, :204], state["optimizers"][0]["state"][0][key])
        assert torch.count_nonzero(moments[key][:, 204:]) == 0
    obs=torch.randn(4,204)
    first_old=torch.nn.functional.linear(obs,old['body.0.weight'],old['body.0.bias'])
    first_new=torch.nn.functional.linear(torch.cat([obs,torch.randn(4,OBS_SIZE-204)],1),new['body.0.weight'],new['body.0.bias'])
    torch.testing.assert_close(first_old,first_new)
    t.train_block(2);t.save(tmp_path/'converted.pt');assert open(path,'rb').read()==raw

def test_mutation_resume_exact_and_pedigree_branch(tmp_path):
    s=Session(tmp_path);s.handle(dict(type='new',config=asdict(configured('auto'))));e=s.trainer.env;a=make_parent(e)
    cfg=asdict(e.config.evolution);cfg['species'][0]['birth_probability']=1
    for v in cfg['species'][0]['genes'].values():v['probability']=1
    s.handle(dict(type='evolution_preview',config=cfg));token=s.snapshot()['preview']['token'];s.handle(dict(type='preview_apply',token=token))
    e.step({a.id:6});s.drain_genetics();child=max(e.agents.values(),key=lambda a:a.id)
    assert pedigree_page(s.store.path,a.id)['descendants']==1
    s.save('遺伝世界');source=(tmp_path/'遺伝世界.pt').read_bytes();s.trainer.train_block(6);expected=s.trainer.env.snapshot();weights=copy.deepcopy(s.trainer.policies[0].state_dict())
    s.load('遺伝世界',True);s.trainer.train_block(6)
    assert s.trainer.env.snapshot()==expected
    assert all(torch.equal(v,s.trainer.policies[0].state_dict()[k]) for k,v in weights.items())
    assert pedigree_page(s.store.path,a.id)['descendants']==1 and (tmp_path/'遺伝世界.pt').read_bytes()==source
    s.store.close()

def test_lifespan_is_real_and_lineage_extinction():
    c=configured('manual');c.max_age=20;e=Ecosystem(c);a=make_parent(e);a.age=0
    e.apply_genome_plan(e.plan_genome_edit(dict(ids=[a.id],method='set',values=dict(lifespan=.5))))
    for _ in range(10):e.step({i:5 for i in e.agents})
    assert a.id in e.dead and e.dead[a.id]['age']==10
    assert e.extinct_lineage_count>=1

def test_genes_change_actual_movement_energy_food_and_vision():
    e=Ecosystem(configured('manual'));a=make_parent(e);a.heading=1;e.food[:]=False;e.food[5,9]=True
    assert not e.observe()[a.id][:49].any()
    e.apply_genome_plan(e.plan_genome_edit(dict(ids=[a.id],method='set',values=dict(speed=1.5,max_health=1.5,max_energy=1.5,recovery=1.5,base_cost=1.5,action_cost=1.5,vision=1.5))))
    assert e.observe()[a.id][:49].any()
    energy=a.energy;e.step({a.id:0});e.step({a.id:0});assert a.x==8 and a.energy<energy-1
    a.energy=120;e.food[a.y,a.x]=True;e.step({a.id:3});assert a.energy==150
    a.age=100;a.energy=150;e.step({a.id:6});child=max(e.agents.values(),key=lambda x:x.id)
    assert child.parent_id==a.id and child.health==150

def test_attack_gene_changes_number_of_hits():
    c=configured('manual');c.predator_fraction=.5;e=Ecosystem(c)
    pred=next(a for a in e.agents.values() if a.species==1);prey=next(a for a in e.agents.values() if a.species==0)
    pred.x,pred.y,pred.heading=4,4,1;prey.x,prey.y=5,4
    e.apply_genome_plan(e.plan_genome_edit(dict(ids=[pred.id],method='set',values=dict(attack=1.5))))
    e.step({pred.id:4,prey.id:5});assert prey.health==40
    e.step({pred.id:4,prey.id:5});assert prey.id in e.dead and e.counts['kills']==1

def test_natural_nonheritable_mutation_does_not_pass_to_grandchild():
    c=configured('auto');sp=c.evolution.species[0];sp.birth_probability=1;sp.heritable=False
    for g in sp.genes.values():g.probability=1
    e=Ecosystem(c);a=make_parent(e);e.step({a.id:6});child=max(e.agents.values(),key=lambda a:a.id)
    assert child.temporary_genes and child.genes==a.genes
    assert child.birth_genes==child.genes and child.birth_expression!=child.birth_genes
    cfg=asdict(e.config.evolution);cfg['mutation_mode']='off';e.configure(dict(evolution=cfg));child.age=200;child.energy=100
    e.step({child.id:6});grandchild=max(e.agents.values(),key=lambda a:a.id)
    assert grandchild.parent_id==child.id and not grandchild.temporary_genes and grandchild.genes==a.genes

def test_missing_pedigree_rejects_restore_without_changing_current_world(tmp_path):
    s=Session(tmp_path);s.save('必要血統');meta=s.trainer.metadata;path=tmp_path/meta['pedigree_file'];path.unlink()
    before=s.trainer.env.snapshot();rng=torch.get_rng_state().clone()
    with pytest.raises(ValueError,match='SQLite'):s.load('必要血統')
    assert s.trainer.env.snapshot()==before and torch.equal(rng,torch.get_rng_state())
    s.store.close()
