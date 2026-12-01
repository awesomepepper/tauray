from common import *
def main():
    assert not (RUN/'results/latest.training.pth').exists()
    files=list((RUN/'code').rglob('*.py'))+list(RUN.glob('*.py'))
    files += [RUN/n for n in ('config.json','env.sh','launch.sh','pt-bindings.json','geometry-index.json')]
    files += [parent.BASE/'core.py',parent.WEIGHT]+list((parent.BASE/'upstream/training').glob('*.py'))
    files += [RUN/'audits'/n for n in ('pt-data.json','pt-loader.json','model-tests.json','protocol.json')]
    assert sha(parent.WEIGHT)==CONFIG['official_weight_sha256']
    write(RUN/'audits/sources.json',dict(files={str(p):sha(p) for p in files},unix=time.time()))
    print('SOURCES FROZEN',len(files),flush=True)
if __name__=='__main__':main()
