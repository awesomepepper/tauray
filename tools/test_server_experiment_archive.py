"""No GPU or server paths needed: archive integrity and safe export tests."""
import importlib.util, hashlib, json, tempfile, unittest
from pathlib import Path

spec=importlib.util.spec_from_file_location('archive_tool',Path(__file__).with_name('server_experiment_archive.py'))
tool=importlib.util.module_from_spec(spec);spec.loader.exec_module(tool)

class ArchiveTests(unittest.TestCase):
    def test_archive_integrity(self):
        self.assertGreater(tool.verify(tool.DEFAULT_ARCHIVE),0)

    def test_mapping_is_single_pass_and_prefix_bounded(self):
        # Mapping destinations must be absolute on the current host.
        new=Path(tempfile.gettempdir()).resolve().as_posix()+'/new'
        another=Path(tempfile.gettempdir()).resolve().as_posix()+'/another'
        m=tool.mappings(['/old='+new,'/new='+another])
        self.assertEqual(tool.relocate('/old/file /oldish/file /new/file',m),new+'/file /oldish/file '+another+'/file')
        self.assertEqual(tool.relocate('/old/file',{'/old':'/new','/new':'/another'}),'/new/file')
        with self.assertRaises(ValueError):tool.mappings(['/=/bad'])
        with self.assertRaises(ValueError):tool.mappings(['/a='+new,'/a='+another])

    def test_export_and_refusal(self):
        with tempfile.TemporaryDirectory() as tmp:
            root=Path(tmp)/'archive';root.mkdir()
            code=root/'snapshots/demo/train.py';code.parent.mkdir(parents=True)
            code.write_text("DATA='/data2/syq/input'\n")
            row=dict(path='snapshots/demo/train.py',sha256=hashlib.sha256(code.read_bytes()).hexdigest())
            (root/'inventory.json').write_text(json.dumps(dict(files=[row])))
            out=Path(tmp)/'export'
            report=tool.export(root,'demo',out,{'/data2/syq':'/local'})
            self.assertEqual((out/'train.py').read_text(),"DATA='/local/input'\n")
            self.assertFalse(report['runnable'])
            with self.assertRaises(ValueError):tool.export(root,'demo',out,{})
            code.write_text('changed')
            with self.assertRaises(ValueError):tool.verify(root)

if __name__=='__main__':unittest.main()
