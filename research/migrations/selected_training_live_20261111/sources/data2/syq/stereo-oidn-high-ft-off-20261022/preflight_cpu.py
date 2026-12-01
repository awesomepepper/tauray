from high_common import *
def main():
    torch.set_num_threads(4);net=Pair()
    expected=base.PairedDataset('off');actual=Dataset()
    rows=[]
    for epoch,index in ((1,0),(1,33),(57,191)):
        expected.epoch=actual.epoch=epoch;a=expected[index];b=actual[index]
        assert a['id']==b['id'] and torch.equal(a['input'],b['input']) and torch.equal(a['target'],b['target'])
        rows.append(dict(epoch=epoch,index=index,sample=a['id'],shape=list(b['input'].shape),exact=True))
        del a,b
    write(ROOT/'cpu-preflight.json',dict(complete=True,initialization=net.initialization,
        initial_sha256=state_hash(net),parameters=sum(p.numel() for p in net.parameters()),
        augmentation_parity=rows,train_samples=len(actual),train_families=base.FAMILIES,
        train_manifest=record(BASE/'config/train-off.json'),test_manifest=record(BASE/'config/test-off.json'),
        loss_source=record(BASE/'upstream/training/loss.py'),model_source=record(Path(sys.modules['model'].__file__)),
        pending=['GPU forward/backward/optimizer','full-frame DDP smoke','formal launch']))
    print(read(ROOT/'cpu-preflight.json'))
if __name__=='__main__':main()
