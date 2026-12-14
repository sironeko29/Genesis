import os
BASE=os.environ["GENESIS_TEST_URL"]
from pathlib import Path
from playwright.sync_api import sync_playwright
import time,json
with sync_playwright() as p:
    browser=p.chromium.launch(headless=True,executable_path=os.getenv('GENESIS_CHROMIUM'))
    page=browser.new_page(viewport=dict(width=1440,height=1100));errors=[]
    page.on('pageerror',lambda e:errors.append(str(e)))
    page.goto(BASE);page.wait_for_function("typeof dnaConfigLoaded!=='undefined' && dnaConfigLoaded")
    def state():return page.request.get(BASE+'/api/state').json()
    def wait(test):
        until=time.monotonic()+30
        while time.monotonic()<until:
            d=state()
            if test(d):return d
            time.sleep(.1)
        raise AssertionError(state())
    def cmd(data):
        old=state()['seq'];assert page.request.post(BASE+'/api/command',data=data).ok
        d=wait(lambda d:d['seq']>old);assert not d.get('error'),d.get('error');return d
    def tab(t):page.locator('#tabs button',has_text=t).click()
    def confirm(action):
        old=state()['seq'];action();wait(lambda d:d['seq']>old)
        page.locator('#dnaPreviewDialog').wait_for(state='visible')
        assert state()['preview']
        old=state()['seq'];page.locator('#dnaPreviewApply').click();d=wait(lambda d:d['seq']>old)
        assert not d.get('error'),d.get('error');return d
    d=cmd(dict(type='new',config=dict(seed=42,initial_population=20,max_population=80,obstacle_fraction=0)))
    run=d['run_id'];page.wait_for_function('(r)=>currentRun===r && dnaRun===r',arg=run)
    assert d['config']['evolution']['mutation_mode']=='off'
    selected=next(a for a in d['world']['agents'] if a['species']==0)
    page.locator('#field').scroll_into_view_if_needed();r=page.locator('#field').bounding_box()
    page.mouse.click(r['x']+(selected['x']+.5)/40*r['width'],r['y']+(selected['y']+.5)/30*r['height']);page.wait_for_function('selected!==null')
    individual=page.evaluate('selected')
    tab('遺伝子研究室');page.locator('.lab-config summary').first.click();page.locator('#dnaExperiment').select_option('evolution');page.locator('#dnaMode').select_option('manual')
    d=confirm(lambda:page.locator('#dnaSettingsPreview').click());assert d['metrics']['enabled']==[False,False]
    page.locator('#dnaMethod').select_option('set');page.locator('#dnaValues').fill('{"speed":1.25,"vision":1.3}')
    old=state()['seq'];page.locator('#dnaEditPreview').click();wait(lambda d:d['seq']>old);page.locator('#dnaPreviewDialog').wait_for(state='visible')
    assert next(a for a in state()['world']['agents'] if a['id']==individual)['genes']['speed']==1
    old=state()['seq'];page.locator('#dnaPreviewCancel').click();wait(lambda d:d['seq']>old);assert next(a for a in state()['world']['agents'] if a['id']==individual)['genes']['speed']==1
    d=confirm(lambda:page.locator('#dnaEditPreview').click());a=next(a for a in d['world']['agents'] if a['id']==individual);assert a['traits']['speed']==1.25 and a['traits']['vision']==4
    page.locator('#dnaHeritable').select_option('false');page.locator('#dnaValues').fill('{"attack":1.2}');d=confirm(lambda:page.locator('#dnaEditPreview').click())
    a=next(a for a in d['world']['agents'] if a['id']==individual);assert a['genes']['attack']==1 and a['temporary_genes']['attack']==1.2
    page.locator('#dnaCopy').click();assert '1.25' in page.locator('#dnaValues').input_value()
    page.locator('.genome-presets summary').click();page.locator('#dnaPresetName').fill('試験遺伝子');old=state()['seq'];page.locator('#dnaPresetSave').click();wait(lambda d:d['seq']>old)
    page.wait_for_function("state.gene_presets?.['試験遺伝子']!==undefined")
    page.locator('#dnaPreset').select_option('試験遺伝子');page.locator('#dnaPresetLoad').click()
    with page.expect_download() as download:page.locator('#dnaDownload').click()
    download.value.save_as('artifacts/gene-export-sample.json')
    page.locator('#dnaImport').set_input_files('artifacts/gene-export-sample.json')
    page.locator('#dnaTarget').select_option('species');page.locator('#dnaHeritable').select_option('true');d=confirm(lambda:page.locator('#dnaEditPreview').click())
    assert all(a['genes']['speed']==1.25 for a in d['world']['agents'] if a['species']==0)
    page.locator('#dnaMethod').select_option('random');page.locator('#dnaTargetDetails summary').click();page.locator('#dnaTarget-speed').check();d=confirm(lambda:page.locator('#dnaEditPreview').click())
    assert d['metrics']['evolution']['species'][0]['mutation_events']>=10
    tab('観戦・介入');page.locator('.view-options summary').click()
    for mode in ('normal','mutants','lineages','heatmap'):page.locator('#dnaFieldMode').select_option(mode)
    page.locator('#dnaHighlight').uncheck();page.locator('.view-options summary').click();tab('遺伝子研究室');page.locator('#dnaNotify').uncheck()
    page.locator('#dnaTreeSelected').click();page.wait_for_function('treeData!==null');assert page.evaluate('treeData.descendants')==0
    page.screenshot(path='artifacts/genetics-lab.png',full_page=True)
    # Natural births fixture: normal NN actions with lower test-only birth-age threshold.
    cfg=d['config'];cfg['initial_population']=3;cfg['predator_fraction']=0;cfg['evolution']['mutation_mode']='auto';cfg['evolution']['experiment_mode']='evolution'
    cfg['species'][0]['birth_age']=0;cfg['species'][0]['birth_energy']=40;cfg['species'][0]['birth_interval']=1
    cfg['evolution']['species'][0]['birth_probability']=1
    for g in cfg['evolution']['species'][0]['genes'].values():g['probability']=1
    d=cmd(dict(type='new',config=cfg));page.wait_for_function('(r)=>dnaRun===r',arg=d['run_id'])
    cmd(dict(type='settings',speed=0));cmd(dict(type='limits',budget=8000))
    page.locator('#pause').click();d=wait(lambda d:d['paused'] and d['status']=='上限到達')
    assert d['metrics']['species_updates']==[0,0] and d['metrics']['evolution']['species'][0]['mutation_events']>0
    child=next(a for a in d['world']['agents'] if a['parent_id'] is not None)
    tab('遺伝子研究室');page.locator('#dnaLineageId').fill(str(child['lineage_id']));page.locator('#dnaTreeLoad').click();page.wait_for_function('treeData!==null && treeData.total>1')
    assert page.locator('#dnaTree circle').count()>1
    page.locator('#dnaTree').scroll_into_view_if_needed();page.screenshot(path='artifacts/pedigree.png',full_page=False)
    before={a['id']:a['genes'] for a in d['world']['agents']}
    page.locator('#dnaMode').select_option('off');d=confirm(lambda:page.locator('#dnaSettingsPreview').click())
    assert all(a['genes']==before[a['id']] for a in d['world']['agents'])
    tab('実験・保存管理');page.locator('#saveName').fill('遺伝子検証');old=state()['seq'];page.locator('#save').click();wait(lambda d:d['seq']>old)
    page.wait_for_function("state.checkpoints.includes('遺伝子検証')")
    page.locator('#checkpoint').select_option('遺伝子検証');old=state()['seq'];page.locator('#branch').click();d=wait(lambda d:d['seq']>old);assert not d['error']
    data=page.request.get(BASE+'/api/pedigree/'+d['run_id']+'?individual='+str(child['id'])).json();assert data['total']>1
    page.set_viewport_size(dict(width=390,height=844))
    for t in ('観戦・介入','種族別の分析','遺伝子研究室','環境・報酬設定','実験・保存管理'):
        tab(t);page.wait_for_timeout(180);assert page.evaluate('document.documentElement.scrollWidth<=innerWidth'),t
    tab('遺伝子研究室');page.screenshot(path='artifacts/mobile-genetics.png',full_page=True)
    assert not errors,errors
    Path('artifacts/browser-v03.json').write_text(json.dumps(dict(errors=errors,checks=['default OFF','settings preview/confirm','cancel leaves genome unchanged','inherited gene edit','temporary gene edit','copy/export/import/presets','species bulk mutation','four visual modes','notification/highlight toggles','tree/descendants','natural mutation births','evolution mode freezes PPO','OFF preserves evolved genes','named save/branch preserves full pedigree','all five tabs at 390px']),indent=2))
    cmd(dict(type='new',config=dict(seed=42)))
    browser.close()
