from pathlib import Path
source=Path('/data3/syq/stereo-oidn-scf-h8-20261028/snapshot.py')
exec(compile(source.read_text(),str(source),'exec'),{'__file__':__file__})
