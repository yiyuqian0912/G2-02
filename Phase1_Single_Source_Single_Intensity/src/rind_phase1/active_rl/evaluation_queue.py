"""Durable independent evaluation jobs: no per-rank barrier or object gather."""
import json
import sqlite3
import time
import zlib


class EvaluationQueue:
    def __init__(self,path,contract=None):
        self.db=sqlite3.connect(str(path),timeout=120,isolation_level=None)
        self.db.execute('PRAGMA journal_mode=WAL')
        self.db.execute('PRAGMA synchronous=FULL')
        self.db.execute('CREATE TABLE IF NOT EXISTS meta(key TEXT PRIMARY KEY,value TEXT)')
        self.db.execute('CREATE TABLE IF NOT EXISTS jobs(id INTEGER PRIMARY KEY,split TEXT,scene INTEGER,budget INTEGER,policy TEXT,state TEXT DEFAULT "pending",owner TEXT,heartbeat REAL,result BLOB,UNIQUE(split,scene,budget,policy))')
        self.db.execute('CREATE INDEX IF NOT EXISTS jobs_state_id ON jobs(state,id)')
        self.db.execute('CREATE INDEX IF NOT EXISTS jobs_owner_state ON jobs(owner,state)')
        self.db.execute('CREATE INDEX IF NOT EXISTS jobs_lease ON jobs(heartbeat) WHERE state="running"')
        if contract is not None:
            value=json.dumps(contract,sort_keys=True)
            old=self.db.execute('SELECT value FROM meta WHERE key="contract"').fetchone()
            if old and old[0]!=value:
                self.db.close();raise ValueError('Evaluation inputs changed; choose a new evaluation directory')
            self.db.execute('INSERT OR IGNORE INTO meta VALUES("contract",?)',(value,))

    def populate(self,jobs):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.executemany('INSERT OR IGNORE INTO jobs(split,scene,budget,policy) VALUES(?,?,?,?)',jobs)
            self.db.execute('COMMIT')
        except Exception:self.db.execute('ROLLBACK');raise

    def claim(self,owner,width,stale_seconds=180):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            self.db.execute('UPDATE jobs SET state="pending",owner=NULL WHERE state="running" AND heartbeat<?',(time.time()-stale_seconds,))
            rows=self.db.execute('SELECT id,split,scene,budget,policy FROM jobs WHERE state="pending" ORDER BY id LIMIT ?',(width,)).fetchall()
            for row in rows:self.db.execute('UPDATE jobs SET state="running",owner=?,heartbeat=? WHERE id=?',(owner,time.time(),row[0]))
            self.db.execute('COMMIT');return rows
        except Exception:self.db.execute('ROLLBACK');raise

    def heartbeat(self,owner):
        self.db.execute('UPDATE jobs SET heartbeat=? WHERE owner=? AND state="running"',(time.time(),owner))

    def finish(self,job_id,owner,result):
        blob=zlib.compress(json.dumps(result,allow_nan=False).encode())
        n=self.db.execute('UPDATE jobs SET state="done",result=?,owner=NULL WHERE id=? AND owner=? AND state="running"',(blob,job_id,owner)).rowcount
        if n!=1:raise RuntimeError('Job ownership lost; stale result was not committed')

    def finish_many(self,owner,results):
        self.db.execute('BEGIN IMMEDIATE')
        try:
            for job_id,result in results:self.finish(job_id,owner,result)
            self.db.execute('COMMIT')
        except Exception:self.db.execute('ROLLBACK');raise

    def release(self,owner):
        self.db.execute('UPDATE jobs SET state="pending",owner=NULL WHERE owner=? AND state="running"',(owner,))

    def counts(self):return dict(self.db.execute('SELECT state,COUNT(*) FROM jobs GROUP BY state'))

    def rows(self,split):
        for (blob,) in self.db.execute('SELECT result FROM jobs WHERE split=? AND state="done" ORDER BY scene,budget,policy',(split,)):
            yield json.loads(zlib.decompress(blob))

    def close(self):self.db.close()
