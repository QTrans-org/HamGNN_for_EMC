"""Check ID splits, blind loading and fixed-geometry T+Vnl mappings."""
import json
from pathlib import Path
import tempfile
import unittest

from easydict import EasyDict
import h5py
import numpy as np
import torch
from torch_geometric.data import Data

from hamgnn.emc.data import EMCDataModule, Graphs, read_split
from hamgnn.emc.h0 import H0Reference, _input, _SCHEMA


class DataTests(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="hamgnn-emc-data-"))
        self.archive = self.root / "graphs.h5"
        self.split = self.root / "split.json"
        self.cfg = EasyDict(
            dataset_params=dict(batch_size=1, graph_data_path=self.archive, split_file=self.split),
            output_nets=dict(HamGNN_out=dict(nao_max=1, ham_type="openmx", collinear_spin=False,
                                             minMagneticMoment=0.1, add_H0=False)),
            emc={})
        with self.split.open("x") as stream:
            json.dump(dict(train=["02"], val=["01"], test=["00"]), stream)
        fields = dict(z=[1], node_counts=[1], spin_length=[2.], spin_vec=[[0., 0., 1.]],
                      cell=np.eye(3)[None], pos=np.zeros((1, 3)), edge_index=[[0, 0], [0, 0]],
                      cell_shift=[[1, 0, 0], [-1, 0, 0]], inv_edge_idx=[1, 0],
                      nbr_shift=[[1., 0., 0.], [-1., 0., 0.]], Son=[[1.]], Soff=[[.1], [.1]],
                      iHon=np.zeros((1, 4)), iHoff=np.zeros((2, 4)), Hoff=np.ones((2, 4)))
        with h5py.File(self.archive, "x") as db:
            for i, key in enumerate(("00", "01", "02")):
                group = db.create_group(key)
                for name, array in fields.items():
                    group[name] = array
                group["Hon"] = np.full((1, 4), float(i))

    def test_load_by_id(self):
        dm = EMCDataModule(self.cfg)
        for loader, key in ((dm.train_dataloader, "02"), (dm.val_dataloader, "01"),
                            (dm.test_dataloader, "00")):
            g = next(iter(loader()))
            self.assertEqual(g.emc_key, key)
            self.assertEqual(g.Hon[0, 0].item(), int(key))
            self.assertEqual(g.batch.tolist(), [0])
            self.assertEqual(g.inv_edge_idx.tolist(), [1, 0])
        stripped = Graphs(self.archive, dm.graphs.head, strip_labels=True)["02"]
        self.assertFalse(any(name in stripped for name in ("Hon", "Hoff", "iHon", "iHoff")))

    def test_invalid_split_and_batch(self):
        with self.assertRaises(ValueError):
            read_split(["00", "01", "5"], self.split)
        with self.assertRaises(ValueError):
            read_split(["00", "01", "02"], None)
        self.cfg.dataset_params.batch_size = 2
        with self.assertRaisesRegex(ValueError, "batch_size"):
            EMCDataModule(self.cfg)

    def test_bare_input(self):
        with (self.root/"INPUT.info").open("x") as stream:
            stream.write("t_in_h 1\nvnl_in_h 1\nvl_in_h 1\n")
        with self.assertRaisesRegex(ValueError, "vl_in_h"):
            _input(self.root)

    def test_h0_embedding(self):
        # Two cells with the second atom represented one supercell to the left.
        path = self.root / "bare.npz"
        with path.open("xb") as handle:
            np.savez(handle, schema=_SCHEMA, release="3.11.0-beta14", cell=np.eye(3),
                     pos=np.zeros((1, 3)), z=[1], mask=[[True]], basis_hash=np.zeros((1, 64)),
                     keys=[[0, 0, 0, 0, 0], [0, 0, 1, 0, 0], [0, 0, -1, 0, 0]],
                     h0_ha=np.array([1., .5, .5])[:, None, None],
                     overlap=np.array([1., .1, .1])[:, None, None])
        g = Data(z=torch.ones(2, dtype=torch.long), basis_hash=torch.zeros(2, 64),
                 emc_dft=json.dumps(dict(abacus_version="3.11.0-beta14")),
                 pos=torch.tensor([[0., 0., 0.], [-1., 0., 0.]]),
                 cell=torch.diag(torch.tensor([2., 1., 1.]))[None],
                 ao_mask=torch.ones(2, 1, dtype=torch.bool),
                 edge_index=torch.tensor([[1, 0, 0, 1], [0, 1, 1, 0]]),
                 cell_shift=torch.tensor([[0, 0, 0], [1, 0, 0], [0, 0, 0], [-1, 0, 0]]),
                 Son=torch.ones(2, 1), Soff=torch.full((4, 1), .1))
        table = H0Reference(path)
        collinear = g.clone()
        table.attach(collinear, True)
        self.assertEqual(collinear.Hoff0.shape, (4, 2, 1))
        self.assertTrue(torch.all(collinear.Hoff0 == .5))
        bad = g.clone()
        bad.Soff[0, 0] = .2
        with self.assertRaisesRegex(ValueError, "overlap"):
            table.attach(bad, False)
        table.attach(g, False)
        self.assertTrue(torch.equal(g.Hoff0, torch.tensor([[.5, 0., 0., .5]]).repeat(4, 1)))
        self.assertTrue(torch.equal(g.iHoff0, torch.zeros_like(g.Hoff0)))
        with self.assertRaisesRegex(ValueError, "already"):
            table.attach(g, False)

    def test_hcontainer_spin_scalar(self):
        from DFT_interfaces.abacus.abacus_csr import ABACUSCSRFile
        from hamgnn.emc.h0 import _read_table
        for header in ("Ionic_Step", "Ionic Step"):
            path = self.root / (header + ".csr")
            with path.open("x") as stream:
                stream.write(f"""{header} 1  # ABACUS version: v3.11.0-beta14
 # print H matrix in real space H(R)
 1 # number of spin directions
 1 # spin index
 2 # number of localized basis
 1 # number of Bravais lattice vector R
 user_defined_lattice
 1.0
 1 0 0
 0 1 0
 0 0 1
 H
 1
 Direct
 0 0 0
 # CSR Format
 #-----------------
 0 0 0 2
 # CSR values
 (1.0,0.0) (1.0,0.0)
 # CSR column indices
 0 1
 # CSR row pointers
 0 1 2
""")
            reader = ABACUSCSRFile(str(path))
            matrix = _read_table(reader, np.zeros((1, 3), dtype=int), np.array([[True, False]]))
            np.testing.assert_array_equal(matrix[0, 0, 0, 0, 0], [[1., 0.], [0., 0.]])
