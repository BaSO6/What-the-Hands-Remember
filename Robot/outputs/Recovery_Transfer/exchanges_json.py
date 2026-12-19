"""Serialization-only adapter for the immutable crossover scorer.

The original report writer encounters a NumPy int64 after its three CSVs
have been written. Keep score_exchanges.py exactly as signed and support only
NumPy integer conversion at the JSON boundary. CLI arguments are unchanged.
"""
import json,runpy
from pathlib import Path
import numpy as np

class Integers(json.JSONEncoder):
    def default(self,value):
        if isinstance(value,np.integer):
            return int(value)
        return super().default(value)

if __name__=='__main__':
    original=json.dumps
    try:
        def dump(*args,**kw):
            return original(*args,cls=Integers,**kw)
        json.dumps=dump
        runpy.run_path(str(Path(__file__).with_name('score_exchanges.py')),run_name='__main__')
    finally:
        json.dumps=original
