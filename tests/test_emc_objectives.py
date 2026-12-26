"""Analytic checks independent of the production model and eigensolver."""
from types import SimpleNamespace
import unittest
import torch

from hamgnn.emc.objectives import errors, bands


class TestObjectives(unittest.TestCase):
    def test_shift_mask_and_gradient(self):
        # One physical orbital and one padded slot, no neighbours.
        h = torch.zeros((1, 16), dtype=torch.float64)
        g = SimpleNamespace(z=torch.tensor([26]), edge_index=torch.empty((2, 0), dtype=torch.long),
                            Hon=h, Hoff=h[:0], iHon=h, iHoff=h[:0],
                            Son=torch.tensor([[1.,0,0,0]]), Soff=torch.empty(0,4))
        head = SimpleNamespace(nao_max=2)
        pred = torch.zeros(2, 4, 4, dtype=torch.float64)
        pred[0, 0, 0], pred[0, 2, 2], pred[0, 1, 1] = 4., 2., 99.
        pred.requires_grad_()
        loss, stats = errors(g, {"hamiltonian":pred}, head, True, False)
        self.assertEqual(stats["raw_H_MAE_Ha"], 0.75)
        self.assertEqual(stats["shift_H_Ha"], 3.)
        self.assertEqual(stats["spin_RMS_Ha"], 1.)
        self.assertEqual(loss["hamiltonian"], 0.25)
        loss["hamiltonian"].backward()
        self.assertEqual(pred.grad[0, 1, 1], 0.)
        self.assertEqual(pred.grad[0, 0, 0], 0.125)
        self.assertEqual(pred.grad[0, 2, 2], -0.125)

    def test_images_and_generalized_bands(self):
        # Scalar S=1+0.2*cos(2*pi*k), spinor H with imaginary hopping.
        g = SimpleNamespace(z=torch.tensor([1]), edge_index=torch.zeros(2, 2, dtype=torch.long),
                            cell_shift=torch.tensor([[1,0,0],[-1,0,0]]))
        head = SimpleNamespace(nao_max=1, num_k=2, k_path=[[0,0,0],[0.25,0,0]], band_num_control=None)
        x = torch.zeros(2, 3, 2, 2, dtype=torch.float64)
        x[0,0,0,0], x[0,0,1,1] = 1., 3.
        x[1,1,0,0], x[1,2,0,0] = 0.25, -0.25
        s = torch.tensor([1.,0.1,0.1],dtype=x.dtype)
        pred = x.clone().requires_grad_()
        e, ref = bands(g, head, pred, x, s, torch.ones(1,1,dtype=torch.bool))
        torch.testing.assert_close(e, torch.tensor([[1/1.2, 3/1.2],[0.5, 3.]],dtype=x.dtype))
        torch.testing.assert_close(e, ref)
        e.sum().backward()
        self.assertAlmostEqual(pred.grad[0,0,0,0].item(), 1+1/1.2)

    def test_resume_keeps_previous_best(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory
        from hamgnn.emc.training import best_record
        with TemporaryDirectory() as tmp:
            a, b = Path(tmp)/"a", Path(tmp)/"b"
            a.write_bytes(b"first")
            b.write_bytes(b"second")
            prior = best_record(a, 0.01)
            self.assertEqual(best_record(b, 0.02, prior), prior)
            self.assertEqual(best_record(b, 0.001, prior)["path"], str(b.resolve()))
            prior["sha256"] = "wrong"
            with self.assertRaises(ValueError):
                best_record(b, 0.02, prior)
