import argparse
import json
import time
from pathlib import Path


def checkpoint_output(parser, output, source=None):
    """Check the actual .pt destination before creating journals or training."""
    from .runtime import safe_name

    path = Path(output).absolute()
    if path.suffix != ".pt":
        parser.error("Checkpoint output must end in .pt")
    try:
        safe_name(path.stem)
    except ValueError as exc:
        parser.error(str(exc))
    if source:
        original = Path(source).resolve()
        # Trainer.save writes a sibling temporary file before the atomic replace.
        for target in (path, path.with_suffix(".tmp")):
            if original == target.resolve() or (
                target.exists() and original.exists() and target.samefile(original)
            ):
                parser.error("Choose a different output to preserve the source checkpoint")
    return path


def main():
    p=argparse.ArgumentParser(description='GENESIS CPU ecosystem')
    sub=p.add_subparsers(dest='command',required=True)
    serve=sub.add_parser('serve')
    serve.add_argument('--host',default='127.0.0.1')
    serve.add_argument('--port',type=int,default=3000)
    serve.add_argument('--directory',default='artifacts')
    train=sub.add_parser('train')
    train.add_argument('--ticks',type=int,default=1024)
    train.add_argument('--seed',type=int,default=42)
    train.add_argument('--population',type=int,default=100)
    train.add_argument('--output',default='artifacts/model.pt')
    train.add_argument('--resume')
    ev=sub.add_parser('evaluate')
    ev.add_argument('checkpoint')
    ev.add_argument('--ticks',type=int,default=500)
    ev.add_argument('--seeds',type=int,nargs='+',default=[101,202,303])
    ev.add_argument('--output',default='artifacts/comparison')
    convert=sub.add_parser('convert',help='V0.1/V0.2の世界を非破壊でV0.3形式へ保存')
    convert.add_argument('source')
    convert.add_argument('--output',required=True)
    args=p.parse_args()
    if args.command=='convert':
        out = checkpoint_output(p, args.output, args.source)
        from .runtime import Session,safe_name
        source=Path(args.source).resolve();session=Session(out.parent)
        session.trainer.load(source);meta=session.trainer.metadata
        sidecar=source.parent/meta['pedigree_file'] if meta.get('pedigree_file') else None
        if sidecar and not sidecar.exists():p.error('対応する血統SQLiteがありません')
        session._new_run(parent=dict(source=source.name),pedigree_source=sidecar)
        session.save(safe_name(out.stem));session.store.close()
        print('Converted:',args.output)
    elif args.command=='serve':
        from .runtime import Runtime
        from .server import create_app
        rt=Runtime(Path(args.directory).resolve())
        try: create_app(rt).run(host=args.host,port=args.port,threaded=True,use_reloader=False)
        finally: rt.close()
    elif args.command=='train':
        from .runtime import Session,safe_name
        from .environment import Config
        from .experiments import export_results
        from dataclasses import asdict
        from collections import deque
        if args.ticks<1: p.error('--ticks must be positive')
        output=checkpoint_output(p, args.output, args.resume);name=safe_name(output.stem)
        session=Session(output.parent)
        if args.resume:
            source=Path(args.resume).resolve();session.trainer.load(source)
            meta=session.trainer.metadata
            sidecar=source.parent/meta['pedigree_file'] if meta.get('pedigree_file') else None
            if sidecar and not sidecar.exists():p.error('対応する血統SQLiteがありません')
            session._new_run(parent=dict(source=source.name),pedigree_source=sidecar)
        else:session.handle(dict(type='new',config=asdict(Config(seed=args.seed,initial_population=args.population,max_population=max(200,args.population)))))
        session.handle(dict(type='limits',budget=10**12));session.speed=0;session.render=False;session.paused=False
        t=session.trainer;start=time.perf_counter();previous=t.steps;rows=deque(maxlen=300)
        for i in range(0,args.ticks,64):
            session.advance(min(64,args.ticks-i));row=session.metrics();rows.append(row)
            print(json.dumps(row),flush=True)
            if session.paused:break
        session.save(name)
        export_results(list(rows),output.with_name(name+'-metrics'))
        report=dict(seconds=time.perf_counter()-start,transitions=t.steps-previous,updates=t.updates,checkpoint=output.name,run_id=session.run_id)
        report['transitions_per_second']=report['transitions']/report['seconds']
        output.with_suffix('.benchmark.json').write_text(json.dumps(report,indent=2))
        session.store.close();print(json.dumps(report),flush=True)
    else:
        from .learning import Trainer
        from .experiments import evaluate,export_results
        if args.ticks < 1: p.error('--ticks must be positive')
        t=Trainer()
        t.load(args.checkpoint)
        rows=evaluate(t,args.seeds,args.ticks)
        export_results(rows,args.output)
        print(json.dumps(rows,indent=2))

if __name__=='__main__': main()
