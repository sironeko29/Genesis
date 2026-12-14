"""UI regression, layout geometry, real local fonts, focus and cancellation."""
import os,json,time
from pathlib import Path
from playwright.sync_api import sync_playwright
BASE=os.environ['GENESIS_TEST_URL'];out=Path('artifacts');errors=[];checks=[]
with sync_playwright() as p:
 b=p.chromium.launch(executable_path='/usr/bin/chromium',headless=True,args=['--no-sandbox']);page=b.new_page(viewport=dict(width=1440,height=1000),locale='ja-JP',timezone_id='Asia/Tokyo')
 page.on('pageerror',lambda e:errors.append(str(e)))
 page.goto(BASE);page.wait_for_function("typeof initialized!=='undefined'&&initialized&&dnaConfigLoaded")
 def state():return page.request.get(BASE+'/api/state').json()
 def cmd(data):
  seq=state()['seq'];page.request.post(BASE+'/api/command',data=data)
  for _ in range(200):
   d=state()
   if d['seq']>seq:
    assert not d['error'],d['error'];return d
   time.sleep(.05)
  raise AssertionError('command timeout')
 cmd(dict(type='new',config=dict(seed=42)))
 cmd(dict(type='limits',budget=10000000))
 cmd(dict(type='save',name='ui-fixture'))
 cmd(dict(type='limits',budget=200000))
 d=cmd(dict(type='load',name='ui-fixture'));page.wait_for_function('(id)=>currentRun===id&&dnaRun===id',arg=d['run_id']);page.evaluate('document.fonts.ready');assert d['metrics']['population']==[80,20]
 page.locator('#tab-manage').click();assert page.locator('#budget').input_value()=='10000000';checks.append('restored actual 10M budget displayed')
 page.locator('#budget').select_option('custom');page.locator('#customBudget').fill('12345');page.wait_for_timeout(1400);assert page.locator('#customBudget').input_value()=='12345' and page.locator('#budget').input_value()=='custom';checks.append('unsent budget draft preserved')
 page.locator('#tab-analysis').click();page.locator('#policy-0-freeze').focus();page.wait_for_timeout(1500);assert page.evaluate('document.activeElement.id')=='policy-0-freeze';checks.append('focus survives repeated polling')
 assert page.locator('#species-0-1').inner_text()=='0.0000' and page.evaluate('F.reward(0.043042)')=='0.0430';assert page.evaluate('F.reward(0.00000003)')=='3.00e-8';checks.append('reward precision including small nonzero values')
 page.locator('#policy-0-freeze').press('Enter');page.wait_for_function('!state.metrics.enabled[0]');assert page.evaluate('document.activeElement.id')=='policy-0-resume'
 page.locator('#policy-0-resume').click();page.wait_for_function('state.metrics.enabled[0]')
 page.locator('#tab-genetics').click();page.locator('.lab-config>summary').click();page.locator('#dnaMode').select_option('both');page.locator('#dnaSettingsPreview').click();page.locator('#dnaPreviewDialog').wait_for(state='visible');assert state()['preview'];page.locator('#dnaPreviewCancel').click();page.wait_for_function('state.preview===null');page.reload();page.wait_for_function('initialized&&dnaConfigLoaded');assert not page.locator('#dnaPreviewDialog').is_visible() and state()['preview'] is None;checks.append('cancel clears pending preview across reload')
 # Unchanged settings are shown honestly and cannot be applied as an experiment change.
 page.locator('#tab-genetics').click();page.locator('.lab-config>summary').click();page.locator('#dnaSettingsPreview').click();page.locator('#dnaPreviewDialog').wait_for(state='visible');assert page.locator('#dnaPreviewApply').is_disabled();assert '変更はありません' in page.locator('#dnaPreviewSummary').inner_text();page.keyboard.press('Escape');page.wait_for_function('state.preview===null');checks.append('no-change preview and Escape cancellation')
 page.locator('#tab-observe').click();page.locator('.view-options>summary').click();page.locator('#dnaFieldMode').select_option('heatmap');assert page.locator('#fieldGene').is_visible();page.locator('#fieldGene').select_option('attack');assert page.locator('#dnaGene').input_value()=='attack';page.locator('#dnaFieldMode').select_option('normal');page.locator('.view-options>summary').click();checks.append('field heatmap ability selector synchronized')
 # Every view fits the viewport width; the full world and legend fit laptop screens.
 measurements=[]
 for width,height in [(1280,800),(1440,1000),(1920,1080),(1024,768),(390,844)]:
  page.set_viewport_size(dict(width=width,height=height))
  for screen in ['observe','analysis','settings','genetics','manage']:
   page.locator('#tab-'+screen).click();page.evaluate('scrollTo(0,0)');page.wait_for_timeout(100)
   m=page.evaluate('''()=>{const r=s=>document.querySelector(s).getBoundingClientRect().toJSON();return {screen:UI.active,width:innerWidth,scroll:document.documentElement.scrollWidth,field:r('#field'),legend:r('.fieldpanel footer'),minFont:Math.min(...[...document.querySelectorAll('label,button,td,th,small')].filter(e=>e.getClientRects().length).map(e=>parseFloat(getComputedStyle(e).fontSize)))}}''')
   assert m['scroll']<=width,(width,screen,m['scroll'])
   assert m['minFont']>=12,(width,screen,m['minFont'])
   if screen=='observe' and width>=1280:assert m['legend']['bottom']<=height,(width,m)
   measurements.append(m)
 checks.append('five views at 390/1024/1280/1440/1920px, no horizontal page overflow, >=12px text')
 checks.append('entire field and legend visible at 1280x800, 1440x1000, 1920x1080')
 page.set_viewport_size(dict(width=1440,height=1000));page.locator('#tab-observe').focus();page.keyboard.press('ArrowRight');assert page.locator('#tab-analysis').get_attribute('aria-selected')=='true';assert page.evaluate('document.activeElement.id')=='tab-analysis';page.keyboard.press('End');assert page.locator('#tab-manage').get_attribute('aria-selected')=='true';checks.append('keyboard tabs: roving focus, arrows, End, aria-selected')
 cdp=page.context.new_cdp_session(page);cdp.send('DOM.enable');cdp.send('CSS.enable');doc=cdp.send('DOM.getDocument');node=cdp.send('DOM.querySelector',dict(nodeId=doc['root']['nodeId'],selector='#tab-manage'));fonts=cdp.send('CSS.getPlatformFontsForNode',dict(nodeId=node['nodeId']));assert any(f['isCustomFont'] and f['glyphCount']>0 for f in fonts['fonts']),fonts;checks.append('bundled Japanese font actually rendered (CDP)')
 page.emulate_media(reduced_motion='reduce');assert page.locator('#pause').evaluate('e=>getComputedStyle(e).transitionDuration')=='0s';checks.append('reduced-motion preference')
 assert not errors,errors
 (out/'browser-v031.json').write_text(json.dumps(dict(checks=checks,errors=errors,fonts=fonts,measurements=measurements),ensure_ascii=False,indent=2));print(json.dumps(dict(checks=checks,errors=errors),ensure_ascii=False,indent=2));b.close()
