"""Preview cancellation must affect UI state only, including RNG and PPO weights."""
import copy
from dataclasses import asdict
import pytest
import torch
from genesis.runtime import Session
from genesis.server import create_app

def test_preview_cancel_keeps_world_policy_and_random_state(tmp_path):
    s=Session(tmp_path)
    before=s.trainer.env.snapshot();rng=torch.get_rng_state().clone()
    weights=copy.deepcopy(s.trainer.policies[0].state_dict());revision=s.trainer.revision
    config=asdict(s.trainer.env.config.evolution);config['mutation_mode']='manual'
    s.handle(dict(type='evolution_preview',config=config));token=s.pending_preview['token']
    with pytest.raises(ValueError,match='一致'):s.handle(dict(type='preview_cancel',token='stale'))
    assert s.pending_preview['token']==token
    s.handle(dict(type='preview_cancel',token=token))
    assert s.snapshot()['preview'] is None
    assert s.trainer.env.snapshot()==before and s.trainer.revision==revision
    assert torch.equal(rng,torch.get_rng_state())
    assert all(torch.equal(v,s.trainer.policies[0].state_dict()[k]) for k,v in weights.items())
    s.store.close()

def test_preview_cancel_route_and_local_font_assets(tmp_path):
    s=Session(tmp_path)
    class Runtime:
        import queue
        commands=queue.Queue()
        def snapshot(self):return {}
    runtime=Runtime();c=create_app(runtime).test_client()
    assert c.post('/api/command',json=dict(type='preview_cancel',token='test')).status_code==202
    assert runtime.commands.get()['type']=='preview_cancel'
    for name in ['ui.js','fonts/genesis-ui-regular.woff','fonts/genesis-ui-bold.woff','fonts/OFL.txt','credits.html']:
        assert c.get('/static/'+name).status_code==200
    s.store.close()
