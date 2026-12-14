"""Disk-backed complete pedigree. Bounded UI pages; recursive counts run in SQLite."""
import sqlite3,json
from pathlib import Path

class ResearchStore:
    def __init__(self,path):
        self.path=Path(path);self.db=sqlite3.connect(self.path)
        self.db.execute('CREATE TABLE IF NOT EXISTS nodes(id INTEGER PRIMARY KEY,parent_id INTEGER,lineage_id INTEGER,species INTEGER,generation INTEGER,birth_tick INTEGER,death_tick INTEGER,mutated INTEGER,data TEXT)')
        self.db.execute('CREATE INDEX IF NOT EXISTS parent_idx ON nodes(parent_id)');self.db.execute('CREATE INDEX IF NOT EXISTS lineage_idx ON nodes(lineage_id)')
    def birth(self,d):
        self.db.execute('INSERT INTO nodes(id,parent_id,lineage_id,species,generation,birth_tick,mutated,data) VALUES(?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET data=excluded.data,mutated=MAX(nodes.mutated,excluded.mutated)',(d['id'],d['parent_id'],d['lineage_id'],d['species'],d['generation'],d['birth_tick'],d['mutated'],json.dumps(d)))
    def death(self,d):self.db.execute('UPDATE nodes SET death_tick=?,mutated=?,data=? WHERE id=?',(d['death_tick'],int(bool(d.get('mutations',[]))),json.dumps(d),d['id']))
    def mutation(self,i):self.db.execute('UPDATE nodes SET mutated=1 WHERE id=?',(i,))
    def commit(self):self.db.commit()
    def backup(self,path):
        with sqlite3.connect(path) as target:self.db.backup(target)
    def close(self):self.db.close()

def pedigree_page(path,individual_id=None,lineage_id=None,offset=0,limit=200):
    with sqlite3.connect(path) as db:
        db.row_factory=sqlite3.Row
        descendants=None;focus=None
        if individual_id is not None:
            focus=db.execute('SELECT * FROM nodes WHERE id=?',(individual_id,)).fetchone()
            if focus is None:raise ValueError('個体の血統記録がありません')
            lineage_id=focus['lineage_id']
            descendants=db.execute('WITH RECURSIVE tree(id) AS (SELECT id FROM nodes WHERE parent_id=? UNION ALL SELECT n.id FROM nodes n JOIN tree t ON n.parent_id=t.id) SELECT COUNT(*) FROM tree',(individual_id,)).fetchone()[0]
        if lineage_id is None:
            row=db.execute('SELECT lineage_id FROM nodes ORDER BY id LIMIT 1').fetchone()
            if row is None:return dict(nodes=[],total=0,descendants=0)
            lineage_id=row[0]
        total=db.execute('SELECT COUNT(*) FROM nodes WHERE lineage_id=?',(lineage_id,)).fetchone()[0]
        rows=[dict(r) for r in db.execute('SELECT id,parent_id,lineage_id,species,generation,birth_tick,death_tick,mutated FROM nodes WHERE lineage_id=? ORDER BY generation,id LIMIT ? OFFSET ?',(lineage_id,limit,offset))]
        return dict(nodes=rows,total=total,offset=offset,limit=limit,lineage_id=lineage_id,focus=dict(focus) if focus else None,descendants=descendants)
