import os
BASE=os.environ["GENESIS_TEST_URL"]
from playwright.sync_api import sync_playwright
from pathlib import Path
import json,time
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,executable_path=os.getenv('GENESIS_CHROMIUM'))
    page=browser.new_page(viewport=dict(width=1440,height=1100))
    errors=[];page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(BASE);page.wait_for_function("initialized === true")
    def state():return page.request.get(BASE+'/api/state').json()
    def wait(test):
        until=time.monotonic()+30
        while time.monotonic()<until:
            d=state()
            if test(d):return d
            time.sleep(.1)
        snapshot = state()
        raise AssertionError({key: snapshot.get(key) for key in
                              ("run_id", "seq", "status", "error", "render", "paused")})
    def cmd(data):
        old=state()['seq'];r=page.request.post(BASE+'/api/command',data=data);assert r.ok
        d=wait(lambda d:d['seq']>old);assert not d.get('error'),d.get('error');return d
    def tab(name):page.locator('#tabs button',has_text=name).click()
    def area(a):
        for k,v in enumerate(a):page.locator('#coord'+str(k)).fill(str(v));page.locator('#coord'+str(k)).press('Tab')
    cmd(dict(type='new',config=dict(seed=42)))
    page.screenshot(path='artifacts/dashboard-v02.png',full_page=True)
    # Bulk addition via UI, untrained group must not overwrite trained policies.
    area([0,0,5,5]);page.locator('#addspecies').select_option('1');page.locator('#addcount').fill('3');page.locator('#addpolicy').select_option('untrained')
    old=state()['seq'];page.locator('#intervention button[type=submit]').click();d=wait(lambda d:d['seq']>old);assert not d['error'];assert d['metrics']['population'][1]==23
    agent=next(a for a in d['world']['agents'] if a['policy_group']==3)
    page.wait_for_function('(id)=>world.agents.some(a=>a.id===id && a.policy_group===3)',arg=agent['id'])
    page.locator('#field').scroll_into_view_if_needed();r=page.locator('#field').bounding_box();page.mouse.click(r['x']+(agent['x']+.5)/40*r['width'],r['y']+(agent['y']+.5)/30*r['height']);page.wait_for_function('selected!==null')
    page.locator('.view-options summary').click();page.locator('#vision').check();page.locator('#track').check();page.locator('.view-options summary').click();page.locator('#zoomin').click();assert page.evaluate('cam.zoom')>1
    page.locator('#intervention summary').click();page.locator('#override-attack').fill('70');old=state()['seq'];page.locator('#editSelected').click();wait(lambda d:d['seq']>old)
    old=state()['seq'];page.locator('#deleteSelected').click();d=wait(lambda d:d['seq']>old);assert str(agent['id']) in d['dead']
    page.locator('summary',has_text='過去の個体を検索').click();page.locator('#lookupId').fill(str(agent['id']));page.locator('#lookupIndividual').click();page.wait_for_function('archived!==null')
    # Field drag selection and food/obstacle operations.
    page.locator('#fit').click();page.locator('#field').scroll_into_view_if_needed();r=page.locator('#field').bounding_box();page.mouse.move(r['x']+20,r['y']+20);page.mouse.down();page.mouse.move(r['x']+120,r['y']+120);page.mouse.up()
    for op in ('food_remove','obstacle_add','obstacle_remove','food_add'):
        page.locator('#operation').select_option(op);old=state()['seq'];page.locator('#intervention button[type=submit]').click();d=wait(lambda d:d['seq']>old);assert not d['error']
    # Named world save, policy save, budget-stop-continue without reload.
    tab('実験・保存管理');page.locator('#saveName').fill('ブラウザ検証');old=state()['seq'];page.locator('#save').click();wait(lambda d:d['seq']>old)
    page.locator('#policyName').fill('ブラウザ方策');old=state()['seq'];page.locator('#policySave').click();wait(lambda d:d['seq']>old)
    page.locator('#budget').select_option('custom');page.locator('#customBudget').fill('100');old=state()['seq'];page.locator('#limitsForm button').click();wait(lambda d:d['seq']>old)
    page.locator('#pause').click();d=wait(lambda d:d['paused'] and d['status']=='上限到達');steps=d['metrics']['learning_steps']
    page.locator('#pause').click();wait(lambda d:d['paused'] and d['metrics']['learning_steps']>steps)
    # Live environment edit, reset/load presets and branch.
    tab('環境・報酬設定');page.locator('#cfg-food_rate').fill('0.008');old=state()['seq'];page.locator('#applyConfig').click();d=wait(lambda d:d['seq']>old);assert d['config']['food_rate']==.008
    page.locator('#presetName').fill('ブラウザ設定');old=state()['seq'];page.locator('#presetSave').click();wait(lambda d:d['seq']>old)
    page.locator('#configReset').click();page.locator('#preset').select_option('ブラウザ設定');page.locator('#presetLoad').click();assert page.locator('#cfg-food_rate').input_value()=='0.008'
    tab('種族別の分析');old=state()['seq'];page.locator('#speciescards button',has_text='学習を固定').first.click();d=wait(lambda d:d['seq']>old);assert d['metrics']['enabled'][0] is False
    page.locator('#chartmetric').select_option('mean_reward');page.screenshot(path='artifacts/analysis-v02.png',full_page=True)
    tab('実験・保存管理');page.locator('#checkpoint').select_option('ブラウザ検証');oldrun=state()['run_id'];old=state()['seq'];page.locator('#branch').click();d=wait(lambda d:d['seq']>old);assert d['run_id']!=oldrun
    page.locator('#policyFile').select_option('ブラウザ方策');old=state()['seq'];page.locator('#policyLoad').click();wait(lambda d:d['seq']>old)
    assert page.request.get(BASE+'/api/journal/'+d['run_id']).ok
    assert page.request.get(BASE+'/api/export.csv').ok
    assert page.request.get(BASE+'/api/history/'+d['run_id']+'.csv').ok
    assert page.request.get(BASE+'/api/history/'+d['run_id']+'.json').json()
    tab('種族別の分析');page.locator('#refreshRuns').click();page.wait_for_function('runs.length>0')
    # A worker snapshot can reach the API before the browser's next poll.
    # Wait for the corresponding UI acknowledgement before toggling again.
    render = page.locator('#render')
    for enabled in (False, True):
        render.set_checked(enabled)
        wait(lambda d: d['render'] is enabled)
        page.wait_for_function("""enabled => state.render === enabled &&
            document.querySelector('#render').checked === enabled &&
            document.querySelector('#renderoff').hidden === enabled""", arg=enabled)
    page.set_viewport_size(dict(width=390,height=844))
    for name in ('観戦・介入','種族別の分析','環境・報酬設定','実験・保存管理'):
        tab(name);page.wait_for_timeout(150);assert page.evaluate('document.documentElement.scrollWidth <= innerWidth'),name
    tab('観戦・介入');page.screenshot(path='artifacts/mobile-v02.png',full_page=True)
    assert not errors,errors
    Path('artifacts/browser-v02.json').write_text(json.dumps(dict(errors=errors,checks=['untrained bulk add','individual selection','ability edit','delete and dead archive','vision','tracking','zoom','drag area','food/obstacle changes','named save','policy save/load','step limit','continue','live config','preset save/load/reset','species freeze','reward graph','branch','headless','journal/CSV exports','four tabs at 390px']),indent=2))
    cmd(dict(type='new',config=dict(seed=42)))
    browser.close()
