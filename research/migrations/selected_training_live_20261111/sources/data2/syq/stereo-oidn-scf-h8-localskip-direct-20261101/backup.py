from pathlib import Path
import runpy
src=Path('/data3/syq/stereo-oidn-scf-h8-20261028/snapshot.py')
exec(compile(src.read_text(), str(src), 'exec'), {'__file__': __file__, '__name__': '__main__'})
