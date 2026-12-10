import unittest
from geoacquire.chem import generate_conformer_summary, rdkit_descriptor_row


class ChemistryTests(unittest.TestCase):
    def test_descriptor_valid_smiles(self):
        row = rdkit_descriptor_row("CCO")
        self.assertEqual(row["valid"], 1)
        self.assertEqual(row["heavy_atoms"], 3)


    def test_conformer_summary_smoke(self):
        row = generate_conformer_summary("CCO", seed=2027, initial_confs=3, keep_confs=2)
        self.assertEqual(row["status"], "ok")
        self.assertGreaterEqual(row["n_kept"], 1)
