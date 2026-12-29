"""A completed wrong expression must fail the semantic copy guard."""
from pathlib import Path
import tempfile, json, unittest
from excerpts import audit
class TestFragments(unittest.TestCase):
 def test_copy(self):
  with tempfile.TemporaryDirectory() as d:
   path=Path(d)/'samples'
   for s,ok in [(' x * x',True),(' 1 * 1',False),(' 1 * x',False),(' x*x',True),(' x**2',False),(' x / x',False)]:
    rows=[dict(case='copy',text=s+' for x in values)\n',mode='mtp',profile='test'),
          dict(case='code',text='if x in seen:\n            return x\n        seen.add(x)\n    return None\n',mode='mtp',profile='test')]
    path.write_text(''.join(json.dumps(x)+'\n' for x in rows))
    answer=audit(path, Path(__file__).resolve().parent.parent/'spec'/'short.tsv')
    self.assertEqual(answer['rows'][0]['copy']['ast_equal'],ok)
    self.assertTrue(answer['rows'][0]['code']['first_function_ast_equal'])
if __name__=='__main__':unittest.main()
