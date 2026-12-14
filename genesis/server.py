import csv,io,json
from pathlib import Path
from flask import Flask,request,jsonify,Response,stream_with_context
from .runtime import safe_name

def create_app(runtime):
    app=Flask(__name__,static_folder='static',static_url_path='/static');app.config['MAX_CONTENT_LENGTH']=256*1024
    @app.get('/')
    def index():return app.send_static_file('index.html')
    @app.get('/api/state')
    def state():return jsonify(runtime.snapshot())
    @app.post('/api/command')
    def command():
        data=request.get_json(silent=True)
        if not isinstance(data,dict):return jsonify(error='JSONオブジェクトが必要です'),400
        if data.get('type') not in {'pause','settings','limits','new','save','load','branch','intervene','configure','policy','policy_save','policy_load','preset_save','evolution_preview','genome_preview','preview_apply','preview_cancel','genome_preset_save'}:return jsonify(error='不明な操作'),400
        # Deep validation and application occur serially in the training worker.
        runtime.commands.put(data);return jsonify(accepted=True),202
    @app.get('/api/export.<fmt>')
    def export(fmt):
        data=runtime.snapshot()
        if fmt=='json':return Response(json.dumps(data,ensure_ascii=False),mimetype='application/json',headers={'Content-Disposition':'attachment; filename=genesis-state.json'})
        if fmt=='csv':
            out=io.StringIO();rows=data.get('history',[])
            if rows:
                w=csv.DictWriter(out,fieldnames=rows[0]);w.writeheader();w.writerows({k:json.dumps(v,ensure_ascii=False) if isinstance(v,(list,dict)) else v for k,v in r.items()} for r in rows)
            return Response(out.getvalue(),mimetype='text/csv',headers={'Content-Disposition':'attachment; filename=genesis-recent.csv'})
        return jsonify(error='json / csv を指定'),400
    @app.get('/api/journal/<run_id>')
    def journal(run_id):
        try:safe_name(run_id)
        except ValueError:return '',400
        path=runtime.directory/'runs'/(run_id+'.jsonl')
        if not path.exists():return '',404
        # Stream current full history without accumulating it in RAM.
        def chunks():
            with path.open('rb') as f:
                while data:=f.read(65536):yield data
        return Response(stream_with_context(chunks()),mimetype='application/x-ndjson',headers={'Content-Disposition':f'attachment; filename={run_id}.jsonl'})
    @app.get('/api/runs')
    def runs():
        rows=[]
        for p in sorted((runtime.directory/'runs').glob('*.jsonl'),reverse=True)[:100]:
            with p.open('rb') as f:
                first=f.readline()
                f.seek(0,2);size=f.tell();f.seek(max(0,size-262144));tail=f.read().decode('utf-8',errors='ignore').splitlines()
            records=[]
            for line in tail:
                try:records.append(json.loads(line))
                except (ValueError,UnicodeError):pass
            m=next((x for x in reversed(records) if x.get('record')=='metrics'),None)
            if m:
                header=json.loads(first);rows.append(dict(run_id=p.stem,metrics=m,config=header.get('config'),parent=header.get('parent')))
        return jsonify(rows)
    @app.get('/api/history/<run_id>.<fmt>')
    def history(run_id,fmt):
        try:safe_name(run_id)
        except ValueError:return '',400
        path=runtime.directory/'runs'/(run_id+'.jsonl')
        if not path.exists() or fmt not in ('json','csv'):return '',404
        def records():
            with path.open(encoding='utf-8') as f:
                for line in f:
                    try:yield json.loads(line)
                    except ValueError:continue
        def chunks():
            if fmt=='json':
                yield '[';first=True
                for row in records():
                    yield ('' if first else ',')+json.dumps(row,ensure_ascii=False);first=False
                yield ']'
            else:
                out=io.StringIO();w=csv.writer(out);w.writerow(['record','time','tick','learning_steps','revision','species_0','species_1','event'])
                yield out.getvalue();out.seek(0);out.truncate(0)
                for row in records():
                    sp=row.get('species',[{},{}])
                    w.writerow([row.get('record'),row.get('time'),row.get('tick'),row.get('learning_steps'),row.get('revision'),json.dumps(sp[0],ensure_ascii=False) if isinstance(sp,list) else '',json.dumps(sp[1],ensure_ascii=False) if isinstance(sp,list) else '',json.dumps(row,ensure_ascii=False) if row.get('record')!='metrics' else ''])
                    yield out.getvalue();out.seek(0);out.truncate(0)
        return Response(stream_with_context(chunks()),mimetype='application/json' if fmt=='json' else 'text/csv',headers={'Content-Disposition':f'attachment; filename={run_id}.{fmt}'})
    @app.get('/api/individual/<run_id>/<int:individual_id>')
    def individual(run_id,individual_id):
        try:safe_name(run_id)
        except ValueError:return '',400
        path=runtime.directory/'runs'/(run_id+'.jsonl')
        if not path.exists():return '',404
        found=None
        with path.open(encoding='utf-8') as f:
            for line in f:
                try:
                    row=json.loads(line)
                    if row.get('record')=='individual_final' and row['individual']['id']==individual_id:found=row['individual']
                except ValueError:continue
        if not found:
            import sqlite3
            database=runtime.directory/'runs'/(run_id+'.sqlite')
            if database.exists():
                with sqlite3.connect(database) as db:
                    row=db.execute('SELECT data FROM nodes WHERE id=? AND death_tick IS NOT NULL',(individual_id,)).fetchone()
                    if row:found=json.loads(row[0])
        return jsonify(found) if found else (jsonify(error='この実験に死亡記録がありません'),404)
    @app.get('/api/pedigree/<run_id>')
    def pedigree(run_id):
        from .research_store import pedigree_page
        try:
            safe_name(run_id)
            path=runtime.directory/'runs'/(run_id+'.sqlite')
            if not path.exists():return jsonify(error='血統データベースがありません'),404
            individual=request.args.get('individual',type=int);lineage=request.args.get('lineage',type=int)
            offset=max(0,request.args.get('offset',0,type=int));limit=min(500,max(1,request.args.get('limit',200,type=int)))
            return jsonify(pedigree_page(path,individual,lineage,offset,limit))
        except ValueError as exc:return jsonify(error=str(exc)),400
    return app
