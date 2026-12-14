import queue
from genesis.server import create_app
class Fake:
    def __init__(self):self.commands=queue.Queue()
    def snapshot(self): return dict(checkpoints=[],history=[],metrics={})
def test_api_validation_and_exports():
    rt=Fake();c=create_app(rt).test_client()
    assert c.get('/').status_code==200
    assert c.get('/static/app.js').status_code==200
    assert c.get('/api/state').status_code==200
    assert c.post('/api/command',json=['invalid']).status_code==400
    assert c.post('/api/command',json=dict(type='new',config=dict(initial_population=5000))).status_code==202
    rt.commands.get()
    assert c.post('/api/command',json=dict(type='load',name='../../foo.pt')).status_code==202
    rt.commands.get()
    assert c.post('/api/command',json=dict(type='load',name='absent.pt')).status_code==202
    rt.commands.get()
    assert c.post('/api/command',json=dict(type='pause',paused=False)).status_code==202
    assert rt.commands.get()['paused'] is False
    assert c.get('/api/export.json').status_code==200
    assert c.get('/api/export.csv').status_code==200
