"""Block-boundary commands and append-only experiment journals, independent of HTTP."""
import multiprocessing as mp
import queue,time,traceback,json,uuid,os,copy
from pathlib import Path
from datetime import datetime,timezone
from collections import deque
import psutil
from dataclasses import asdict
from .config import Config,preset
from .learning import Trainer
from .genetics import GENES,digest
from .research_store import ResearchStore

def utc():return datetime.now(timezone.utc).isoformat()
def safe_name(value):
    if not isinstance(value,str) or not value or len(value)>80 or any(not (c.isalnum() or c in '-_') for c in value):raise ValueError('名前は80字以内の英数字・日本語・ハイフン・下線')
    return value

def atomic_json(path,data):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(data,ensure_ascii=False),encoding='utf-8');os.replace(tmp,path)

class Session:
    def __init__(self,directory):
        self.root=Path(directory);self.root.mkdir(parents=True,exist_ok=True)
        for d in ('runs','presets','policies','gene-presets'): (self.root/d).mkdir(exist_ok=True)
        self.trainer=Trainer();self.paused=True;self.speed=32;self.render=True
        self.budget=200000;self.duration=None;self.target=200000;self.active_seconds=0.
        self.autosave=50000;self.last_save=0;self.memory_limit=4096;self.cpu_limit=98;self.cpu_grace=5.;self.cpu_high=0.
        self.stop_reason='準備完了';self.error=None;self.rate=0.;self.seq=0;self.last_result=None
        self.proc=psutil.Process();self.cpu=0.;self.ram=0.;self.last_resource=0
        self.pending_preview=None;self.saved_sidecars={}
        self.events=deque(maxlen=500);self.history=deque(maxlen=300);self._new_run()
    def _new_run(self,parent=None,pedigree_source=None):
        self.run_id=datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%S')+'-'+uuid.uuid4().hex[:8]
        self.journal=self.root/'runs'/(self.run_id+'.jsonl')
        if hasattr(self,'store'):self.store.close()
        database=self.root/'runs'/(self.run_id+'.sqlite')
        if pedigree_source and Path(pedigree_source).exists():
            import shutil
            shutil.copy2(pedigree_source,database)
        self.store=ResearchStore(database);self.pending_preview=None
        self.events.clear();self.history.clear();self.event('experiment_start',parent=parent,config=asdict(self.trainer.env.config));self.drain_genetics();self.record_metrics()
    def event(self,kind,**payload):
        entry=dict(time=utc(),tick=self.trainer.env.tick,learning_steps=self.trainer.steps,revision=self.trainer.revision,kind=kind)
        entry.update(payload)
        self.events.append(entry)
        with self.journal.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(record='event',**entry),ensure_ascii=False)+'\n')
        return entry
    def drain_final_records(self):
        with self.journal.open('a',encoding='utf-8') as f:
            while self.trainer.env.final_records:
                a=self.trainer.env.final_records.popleft();self.store.death(a)
                f.write(json.dumps(dict(record='individual_final',time=utc(),learning_steps=self.trainer.steps,individual=a),ensure_ascii=False)+'\n')
        self.store.commit()
    def drain_genetics(self):
        env=self.trainer.env
        while env.genetic_records:
            item=env.genetic_records.popleft()
            if item['kind']=='pedigree':
                self.store.birth(item['individual'])
                with self.journal.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(record='pedigree',time=utc(),learning_steps=self.trainer.steps,**item),ensure_ascii=False)+'\n')
            else:
                self.store.mutation(item['individual_id']);self.event('mutation',**{k:v for k,v in item.items() if k!='kind'})
        self.store.commit()
    def metrics(self):
        t=self.trainer
        return dict(t.env.metrics(),learning_steps=t.steps,updates=t.updates,episodes=t.episodes,
            species_steps=[t.group_steps[s]+t.group_steps[s+2] for s in (0,1)],
            species_updates=[t.group_updates[s]+t.group_updates[s+2] for s in (0,1)],
            group_steps=t.group_steps.copy(),group_updates=t.group_updates.copy(),enabled=[b and t.env.config.evolution.learning for b in t.enabled],requested_enabled=t.enabled.copy(),evolution=t.env.genetics_metrics(),
            revision=t.revision,steps_per_second=self.rate,cpu_percent=self.cpu,memory_mb=self.ram,loss=t.last_loss)
    def record_metrics(self):
        m=self.metrics();self.history.append(m)
        with self.journal.open('a',encoding='utf-8') as f:f.write(json.dumps(dict(record='metrics',time=utc(),**m))+'\n')
    def save(self,name):
        name=safe_name(name);t=self.trainer
        # Embedded recent history + immutable journal identity. Full journals accompany distribution.
        self.drain_genetics();self.drain_final_records()
        sidecar=name+'-'+uuid.uuid4().hex[:8]+'.sqlite';self.store.backup(self.root/sidecar)
        t.metadata=dict(pedigree_file=sidecar,run_id=self.run_id,events=list(self.events),history=list(self.history),budget=self.budget,duration=self.duration,
             active_seconds=self.active_seconds,target=self.target,autosave=self.autosave,memory_limit=self.memory_limit,cpu_limit=self.cpu_limit)
        t.save(self.root/(name+'.pt'));self.last_save=t.steps
        old=self.saved_sidecars.get(name);self.saved_sidecars[name]=sidecar
        if old and old!=sidecar:(self.root/old).unlink(missing_ok=True)
        self.event('save',name=name)
    def load(self,name,branch=False):
        safe_name(name)
        import torch,sqlite3
        rng_before=torch.get_rng_state()
        try:
            candidate=Trainer();candidate.load(self.root/(name+'.pt'))
            meta=getattr(candidate,'metadata',{})
            filename=meta.get('pedigree_file')
            if filename:
                if not isinstance(filename,str) or Path(filename).name!=filename:raise ValueError('血統ファイル名が不正です')
                if not (self.root/filename).exists():raise ValueError('血統SQLiteがありません。世界.ptと対応する.sqliteを同じフォルダに戻してください')
                con=sqlite3.connect(self.root/filename)
                try:con.execute('SELECT id FROM nodes LIMIT 1').fetchone()
                finally:con.close()
        except Exception:
            torch.set_rng_state(rng_before);raise
        self.trainer=candidate;t=candidate
        self.paused=True;self.stop_reason='分岐を作成しました' if branch else '復元しました';self.last_save=t.steps
        self.budget=meta.get('budget',200000);self.duration=meta.get('duration');self.autosave=meta.get('autosave',50000)
        self.memory_limit=meta.get('memory_limit',4096);self.cpu_limit=meta.get('cpu_limit',98)
        # Every restore is a new journal so the source run remains unchanged.
        self._new_run(parent=dict(checkpoint=name,run_id=meta.get('run_id'),branch=branch),pedigree_source=self.root/meta['pedigree_file'] if meta.get('pedigree_file') and Path(meta['pedigree_file']).name==meta['pedigree_file'] else None)
        self.history.clear();self.history.extend(meta.get('history',[]));self.record_metrics();self.target=None if self.budget is None else t.steps+self.budget;self.active_seconds=0.
        self.event('branch' if branch else 'restore',name=name,source_version=t.loaded_version)
    def handle(self,cmd):
        t=self.trainer;kind=cmd['type'];self.error=None
        if kind=='pause':
            paused=cmd['paused']
            if not isinstance(paused,bool):raise ValueError('停止状態は真偽値')
            if not paused:
                if not t.env.agents:raise ValueError('全個体が絶滅しています。介入で再投入してください')
                if self.stop_reason=='上限到達':
                    self.target=None if self.budget is None else t.steps+self.budget;self.active_seconds=0.
                self.stop_reason='学習中'
            else:self.stop_reason='手動停止'
            self.paused=paused;self.event('pause' if paused else 'resume')
        elif kind=='settings':
            speed=cmd.get('speed',self.speed)
            if speed not in (4,32,128,0):raise ValueError('速度が不正です')
            self.speed=speed;self.render=bool(cmd.get('render',self.render))
        elif kind=='preview_cancel':
            if self.pending_preview and cmd.get('token')!=self.pending_preview['token']:raise ValueError('取り消すプレビューが一致しません')
            self.pending_preview=None
        elif kind=='limits':
            b=cmd.get('budget',self.budget);duration=cmd.get('duration',self.duration)
            if b is None and duration is None and not cmd.get('explicit_unlimited'):raise ValueError('無制限を明示選択してください')
            if b is not None and (not isinstance(b,int) or not 1<=b<=10**12):raise ValueError('ステップ上限が不正です')
            if duration is not None and (not isinstance(duration,(int,float)) or not 1<=duration<=31536000):raise ValueError('時間は1秒～1年')
            auto=cmd.get('autosave',self.autosave);mem=cmd.get('memory_limit',self.memory_limit);cpu=cmd.get('cpu_limit',self.cpu_limit)
            if not isinstance(auto,int) or not 1000<=auto<=10**9 or not 256<=mem<=131072 or not 1<=cpu<=100:raise ValueError('自動保存間隔・安全条件が範囲外です')
            self.budget=b;self.duration=duration;self.autosave=auto;self.memory_limit=mem;self.cpu_limit=cpu
            self.target=None if b is None else t.steps+b;self.active_seconds=0.;self.event('limits',budget=b,duration=duration,autosave=auto,memory_limit=mem,cpu_limit=cpu)
        elif kind=='new':
            cfg=Config(**cmd.get('config',{}));self.trainer=Trainer(cfg,cfg.seed);self.paused=True;self.stop_reason='新規実験・停止中'
            self.target=None if self.budget is None else self.budget;self.active_seconds=0.;self.last_save=0;self._new_run()
        elif kind in ('save','load','branch'):
            if kind=='save':self.save(cmd.get('name','manual'))
            else:self.load(cmd['name'],kind=='branch')
        elif kind=='intervene':
            result=t.env.intervene(cmd['operation']);t.revision+=1;self.last_result=result
            self.event('intervention',operation=cmd['operation'],result=result);self.drain_genetics();self.drain_final_records();self.record_metrics()
        elif kind=='configure':
            if 'evolution' in cmd['patch'] and cmd['patch']['evolution']!=asdict(t.env.config.evolution):raise ValueError('遺伝設定は専用のプレビューと確認で適用してください')
            t.env.configure(cmd['patch']);t.revision+=1;self.event('environment_change',patch=cmd['patch']);self.record_metrics()
        elif kind=='policy':
            t.control(cmd['species'],cmd['action']);self.event('policy',species=cmd['species'],action=cmd['action']);self.record_metrics()
        elif kind in ('policy_save','policy_load'):
            name=safe_name(cmd['name']);species=cmd['species']
            if species not in (0,1):raise ValueError('種族が不正です')
            path=self.root/'policies'/(name+'.pt')
            if kind=='policy_save':t.save_policy(path,species)
            else:t.load_policy(path,species)
            self.event(kind,name=name,species=species)
        elif kind=='preset_save':
            if cmd['name'] in ('A','B','C','D'):raise ValueError('A～Dは組み込みプリセット名のため上書きできません')
            cfg=Config(**cmd.get('config',asdict(t.env.config)));atomic_json(self.root/'presets'/(safe_name(cmd['name'])+'.json'),asdict(cfg));self.event('preset_save',name=cmd['name'])
        elif kind in ('evolution_preview','genome_preview','preview_apply','genome_preset_save'):
            self.handle_genetics(cmd)
        else:raise ValueError('不明な操作です')
        self.seq+=1
    def monitor_resources(self):
        now=time.monotonic()
        if now-self.last_resource>=1:
            interval=now-self.last_resource if self.last_resource else 1
            self.cpu=psutil.cpu_percent();self.ram=self.proc.memory_info().rss/1048576;self.last_resource=now
            self.cpu_high=self.cpu_high+min(interval,2) if self.cpu>self.cpu_limit and not self.paused else 0
    def advance(self,ticks=16):
        if self.paused:return
        start=time.monotonic();before=self.trainer.steps;before_pop=self.trainer.env.metrics()['population']
        self.trainer.train_block(ticks);elapsed=time.monotonic()-start
        self.rate=(self.trainer.steps-before)/max(elapsed,1e-9)
        if self.speed:time.sleep(min(.02,max(0,ticks/self.speed-elapsed)))
        for s,n in enumerate(before_pop):
            if n and not any(a.species==s for a in self.trainer.env.agents.values()):self.event('extinction',species=s)
        self.monitor_resources()
        self.drain_genetics();self.drain_final_records()
        self.record_metrics()
        if self.trainer.steps-self.last_save>=self.autosave:self.save('auto-'+self.run_id)
        if not self.trainer.env.agents:self.stop('全個体絶滅')
        elif (self.target is not None and self.trainer.steps>=self.target) or (self.duration is not None and self.active_seconds>=self.duration):self.stop('上限到達')
        elif self.ram>self.memory_limit or self.cpu_high>=self.cpu_grace:self.stop('安全条件超過（メモリまたはCPU）')
    def stop(self,reason):
        self.paused=True;self.stop_reason=reason;self.event('stop',reason=reason);self.save('auto-'+self.run_id)
    def snapshot(self):
        return dict(version='0.3.1',run_id=self.run_id,world=self.trainer.env.snapshot() if self.render else None,
            dead=dict(self.trainer.env.dead),config=asdict(self.trainer.env.config),metrics=self.metrics(),history=list(self.history),events=list(self.events),
            preview=self.public_preview(),gene_presets={p.stem:json.loads(p.read_text(encoding='utf-8')) for p in sorted((self.root/'gene-presets').glob('*.json'))[:200]},paused=self.paused,render=self.render,speed=self.speed,status=self.stop_reason,error=self.error,seq=self.seq,result=self.last_result,
            limits=dict(budget=self.budget,target=self.target,duration=self.duration,active_seconds=self.active_seconds,autosave=self.autosave,memory_limit=self.memory_limit,cpu_limit=self.cpu_limit),
            checkpoints=sorted(p.stem for p in self.root.glob('*.pt')),policies=sorted(p.stem for p in (self.root/'policies').glob('*.pt')),
            presets={**{k:asdict(preset(k)) for k in 'ABCD'},**{p.stem:json.loads(p.read_text(encoding='utf-8')) for p in (self.root/'presets').glob('*.json')}})

    def public_preview(self):
        if not self.pending_preview:return None
        p=self.pending_preview
        return {k:v for k,v in p.items() if k not in ('plan','rng_before','rng_after')}

    def handle_genetics(self,cmd):
        t=self.trainer;env=t.env;kind=cmd['type']
        if kind=='genome_preset_save':
            name=safe_name(cmd['name']);a=env.agents.get(cmd['id'])
            if a is None:raise ValueError('選択した生存個体がありません')
            atomic_json(self.root/'gene-presets'/(name+'.json'),dict(version=3,species=a.species,values=copy.deepcopy(a.genes)))
            self.event('genome_preset_save',name=name,individual_id=a.id);return
        if kind=='preview_apply':
            p=self.pending_preview
            if not p or cmd.get('token')!=p['token'] or p['revision']!=t.revision:raise ValueError('プレビューが期限切れです。再作成してください')
            if p['kind']=='evolution':
                env.configure(dict(evolution=p['config']));t.revision+=1;self.event('evolution_settings',config=p['config'])
            else:
                self.last_result=env.apply_genome_plan(p['plan']);t.revision+=1;self.event('genome_edit',operation=p['plan']['operation'],result=self.last_result)
            self.pending_preview=None;self.drain_genetics();self.record_metrics();return
        token=uuid.uuid4().hex
        if kind=='evolution_preview':
            config=asdict(env.config);config['evolution']=cmd['config'];candidate=Config(**config)
            env.validate_evolution(candidate.evolution)
            self.pending_preview=dict(token=token,revision=t.revision,kind='evolution',config=asdict(candidate.evolution),before=asdict(env.config.evolution),targets=len(env.agents))
        else:
            plan=env.plan_genome_edit(cmd['operation'])
            self.pending_preview=dict(token=token,revision=t.revision,kind='genome',plan=plan,heritable=plan['heritable'],targets=len(plan['rows']),changes=[dict(id=r['id'],genes_before=r['before'],changes=r['changes']) for r in plan['rows']])

def worker(commands,snapshots,directory):
    session=Session(directory);last_publish=0;last_loop=time.monotonic();next_block=0
    while True:
        now=time.monotonic()
        if not session.paused:session.active_seconds+=now-last_loop
        last_loop=now
        try:
            session.monitor_resources()
            for _ in range(50):
                try:cmd=commands.get_nowait()
                except queue.Empty:break
                if cmd.get('type')=='stop':return
                try:session.handle(cmd)
                except Exception as exc:
                    session.error=str(exc);session.event('command_error',command=cmd,error=str(exc));session.seq+=1
                next_block=0
            if not session.paused and now>=next_block:
                start=time.monotonic();session.advance()
                next_block=start+(16/session.speed if session.speed else 0)
            else:time.sleep(.02)
            if time.monotonic()-last_publish>.35:
                data=session.snapshot()
                try:snapshots.put_nowait(data)
                except queue.Full:
                    try:snapshots.get_nowait()
                    except queue.Empty:pass
                    try:snapshots.put_nowait(data)
                    except queue.Full:pass
                last_publish=time.monotonic()
        except Exception as exc:
            traceback.print_exc();session.paused=True;session.error=str(exc);session.stop_reason='内部エラー・停止中';time.sleep(.1)

class Runtime:
    def __init__(self,directory):
        self.directory=Path(directory);context=mp.get_context('spawn');self.commands=context.Queue();self.snapshots=context.Queue(maxsize=2)
        self.process=context.Process(target=worker,args=(self.commands,self.snapshots,str(directory)),daemon=True)
        self.latest=dict(status='ワーカー起動中',paused=True,world=None,metrics={},history=[],events=[],checkpoints=[],config={},presets={})
        import threading
        self.lock=threading.Lock();self.process.start()
    def snapshot(self):
        with self.lock:
            while True:
                try:self.latest=self.snapshots.get_nowait()
                except queue.Empty:break
            if not self.process.is_alive():self.latest['error']='学習ワーカーが停止しています'
            return self.latest
    def close(self):
        self.commands.put(dict(type='stop'));self.process.join(5)
        if self.process.is_alive():self.process.terminate()
