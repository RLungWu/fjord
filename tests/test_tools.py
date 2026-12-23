import unittest
import tempfile
from pathlib import Path
from fjord.tools import Shelf


class Tools(unittest.TestCase):
    def test_boundary(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            for name, value in [('ok','hi'), ('binary','\0'), ('large','a'*4097)]:
                (root/name).write_text(value)
            (root/'link').symlink_to(root/'ok')
            with Shelf(root) as s:
                self.assertEqual(s.execute(dict(tool='list_files'))['output'], ['ok'])
                for path in ['../ok',str(root/'ok'),'link','binary','large',None]:
                    self.assertFalse(s.execute(dict(tool='read_file',path=path))['ok'])
