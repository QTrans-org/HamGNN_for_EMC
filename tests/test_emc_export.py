"""Check the EMC export boundary using a single active orbital and two images."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
import yaml

from easydict import EasyDict
import numpy as np
import torch
from torch_geometric.data import Data

from hamgnn.emc import Response
from hamgnn.emc.export import export


class _Head(torch.nn.Module):
    ham_type = "abacus"
    nao_max = 27
    abacus_basis = {"H": {"shells": [1, 0, 0, 0], "valence": 1, "digest": "00" * 64}}
    min_magnetic_moment = 0.1
    collinear_spin = use_spin_length = True
    add_H0 = zero_point_shift = calculate_band_energy = soc_switch = False
    flip_y_sign = 1

    def forward(self, graph, factors, return_response=False):
        if not return_response or "Hon" in graph or "Hoff" in graph:
            raise AssertionError("Export must compute the response without DFT label inputs")
        onsite, offsite = factors
        response = Response.build(graph, graph.inv_edge_idx, onsite, offsite, onsite, offsite,
                                  self.min_magnetic_moment, True, flip_y_sign=self.flip_y_sign)
        return dict(response=response, hamiltonian=response.spin_blocks(True))


class _Model(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.output_module = _Head()
        self.scale = torch.nn.Parameter(torch.ones(1))

    def representation(self, graph):
        if "Hon" in graph or "Hoff" in graph:
            raise AssertionError("Label leakage")
        return (self.scale * graph.Son.reshape(1, 27, 27),
                self.scale * graph.Soff.reshape(2, 27, 27))


class TestExport(unittest.TestCase):
    def setUp(self):
        self.root = Path(tempfile.mkdtemp(prefix="hamgnn-emc-export-"))
        self.model = _Model()
        self.reference = self.root / "reference.npz"
        shift = torch.tensor([[1, 0, 0], [-1, 0, 0]])
        overlap = torch.zeros(1, 27 * 27)
        overlap[0, 0] = 1.0
        self.graph = Data(
            z=torch.tensor([1]), z_valence=torch.tensor([1]), nelec=torch.tensor([1.0]),
            basis_hash=torch.zeros(1, 64, dtype=torch.uint8), node_counts=torch.tensor([1]),
            ao_mask=torch.arange(27).reshape(1, 27) == 0, image_shift=torch.zeros(1, 3, dtype=torch.long),
            cell=torch.eye(3).unsqueeze(0), pos=torch.zeros(1, 3), nbr_shift=shift.float(),
            edge_index=torch.zeros(2, 2, dtype=torch.long), inv_edge_idx=torch.tensor([1, 0]),
            cell_shift=shift, spin_length=torch.tensor([0.8]), spin_vec=torch.tensor([[0., 0., 1.]]),
            Son=overlap, Soff=overlap.repeat(2, 1) / 8,
            Hon=torch.zeros(1, 2, 729), Hoff=torch.zeros(2, 2, 729))
        np.savez(self.reference, graph={"ref": self.graph})
        ckpt = self.root / "test.ckpt"
        torch.save(dict(state_dict=self.model.state_dict()), ckpt)
        self.cfg = EasyDict(setup=dict(checkpoint_path=str(ckpt)), representation_nets=dict(HamGNN_pre={}),
                            output_nets=dict(HamGNN_out={}), emc=dict(reference_path=str(self.reference),
                            export_dir=str(self.root / "export")))

    def test_factorized_and_csr(self):
        first = self.root / "export"
        record = export(self.cfg, self.model)
        self.assertEqual(record, json.loads((first / "complete.json").read_text()))
        self.assertEqual(record["response_format"], "factorized")
        snapshot = yaml.safe_load((first/"config.yaml").read_text())
        head = snapshot["output_nets"]["HamGNN_out"]
        self.assertEqual(head["minMagneticMoment"], self.model.output_module.min_magnetic_moment)
        self.assertTrue(head["collinear_spin"])
        self.assertFalse(head["zero_point_shift"])
        self.assertEqual(record["reference_errors"]["valid_directed_AO_pairs"], 3)
        self.assertIsNone(record["reference_errors"]["spin_odd"]["relative_frobenius"])
        for path, name in [(self.reference, "reference"), (first / "response.npz", "response"),
                           (first / "hamiltonian.npy", "hamiltonian")]:
            self.assertEqual(record[name + "_sha256"], hashlib.sha256(path.read_bytes()).hexdigest())
        with self.assertRaises(FileExistsError):
            export(self.cfg, self.model)

        # Dropping both labels must change neither H nor any response coefficient.
        del self.graph.Hon
        del self.graph.Hoff
        reference = self.root / "blind.npz"
        np.savez(reference, graph={"ref": self.graph})
        second = self.root / "csr"
        self.cfg.emc.reference_path = str(reference)
        self.cfg.emc.export_dir = str(second)
        self.cfg.emc.response_format = "csr"
        other = export(self.cfg, self.model)
        self.assertEqual(other["response_format"], "csr")
        self.assertNotIn("reference_errors", other)
        self.assertEqual(other["hamiltonian_sha256"], record["hamiltonian_sha256"])
        with np.load(first / "response.npz") as a, np.load(second / "response.npz") as b:
            for key in set(a.files) - {"provenance"}:
                np.testing.assert_array_equal(a[key], b[key])
        manifest = json.loads((second / "qtrans/manifest.json").read_text())
        self.assertEqual(manifest["response_sha256"], other["response_sha256"])
        self.assertEqual(manifest["ao_count"], 1)
        np.testing.assert_allclose(manifest["spin"], [0.4])

    def test_reject_bad_provenance_and_conventions(self):
        self.cfg.emc.checkpoint_sha256 = "0" * 64
        with self.assertRaisesRegex(ValueError, "SHA256"):
            export(self.cfg, self.model)
        self.cfg.emc.checkpoint_sha256 = None
        self.model.output_module.flip_y_sign = -1
        with self.assertRaisesRegex(ValueError, "spin convention"):
            export(self.cfg, self.model)
        self.assertFalse((self.root / "export").exists())


if __name__ == "__main__":
    unittest.main()
