import ast,sys,tempfile,unittest
from pathlib import Path
import numpy as np
import pandas as pd
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/"src"))
from simofish_repro.metrics import agreement
from simofish_repro.dataset import label_count,require_new_output,SESSIONS
from simofish_repro.integrity import check_weight
from simofish_repro.replay import compare

class ScientificChecks(unittest.TestCase):
    def test_identity(self):
        r=agreement([1,2,3],[1,2,3]); self.assertEqual(r["CCC"],1); self.assertEqual(r["sMAPE_percent"],0); self.assertEqual(r["MAE"],0)
    def test_offset_and_sample_variance(self):
        r=agreement([1,2,3],[2,3,4]); self.assertEqual(r["MAE"],1); self.assertEqual(r["RMSE"],1); self.assertAlmostEqual(r["CCC"],2/3); self.assertEqual(r["BA_bias"],1)
    def test_missing_and_zero(self):
        r=agreement([0,np.nan,2],[0,4,np.nan]); self.assertEqual(r["n"],1); self.assertTrue(np.isnan(r["CCC"]))
        with self.assertRaises(ValueError): agreement([np.nan],[1])
    def test_comparison_rejects_corruption(self):
        a=pd.DataFrame({"id":[1,2],"metric":[.1,.2]})
        with self.assertRaises(AssertionError): compare(a,a.iloc[:1],["id"])
        b=a.copy(); b.loc[0,"metric"]=.3
        with self.assertRaises(AssertionError): compare(a,b,["id"])
    def test_dataset_label_and_paths(self):
        with tempfile.TemporaryDirectory() as tmp:
            p=Path(tmp)/"label.txt"; p.write_text("0 0 0 1 0 0 1\n"); self.assertEqual(label_count(p),1)
            for output in [Path(tmp),Path(tmp)/"child",Path(tmp).parent]:
                with self.assertRaises(ValueError): require_new_output(Path(tmp),output)
        ids=[s for split in SESSIONS.values() for s in split]; self.assertEqual(len(ids),len(set(ids)))
    def test_weight_hashes(self):
        check_weight(ROOT,ROOT/"models/yolo26s-seg-paired.pt","YOLO26s-seg-paired")
        check_weight(ROOT,ROOT/"models/yolo11s-seg-paired.pt","YOLO11s-seg-paired")
        check_weight(ROOT,ROOT/"models/yolo11s-seg-comparator.pt","YOLO11s-seg-comparator")
    def test_fpmaft_entry_point_present(self):
        tree=ast.parse((ROOT/"src/simofish_repro/fpmaft.py").read_text())
        names={n.name for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        self.assertIn("run_fp_maft",names); self.assertIn("FixedPopulationMAFT",names)

if __name__=="__main__": unittest.main()
