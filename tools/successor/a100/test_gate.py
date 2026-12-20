import hashlib
import tempfile
from pathlib import Path
import unittest
from check_pa import passed, checked, postcheck, TARGETS

class Results(unittest.TestCase):
    def test_fail_closed(self):
        base=dict(passes_64k=True,capacity={},passes_capacity=True,correct_edits=3)
        self.assertTrue(passed(base))
        for key,value in (('passes_64k',False),('passes_capacity',False),('correct_edits',2)):
            with self.subTest(key=key):
                self.assertFalse(passed({**base,key:value}))

    def test_coverage(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/'results'
            folder.mkdir()
            out=folder/'one.jsonl'
            out.write_bytes(b'one\n')
            digest=hashlib.sha256(out.read_bytes()).hexdigest()
            line=f'{digest}  one.jsonl\n'
            manifest=folder/'SHA256SUMS'
            for value in ('',line*2,line.replace('one','../one')):
                manifest.write_text(value)
                self.assertRaises(ValueError,checked,folder)
            manifest.write_text(line)
            checked(folder)
            (folder/'missed.csv').write_text('1,2')
            self.assertRaises(ValueError,checked,folder)

    def test_model_digests(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)
            (p/'after.log').write_text('matches\n')
            data=TARGETS['weights']+'  base.dpf\n'+TARGETS['table']+'  table.dpf\n'
            (p/'observed.sha').write_text(data)
            postcheck(p)
            (p/'observed.sha').write_text(data.replace('base.dpf','table.dpf'))
            self.assertRaises(ValueError,postcheck,p)
