"""Independent tests of the production factorization and QTrans CSR convention."""
import unittest
from pathlib import Path
from tempfile import mkdtemp
from types import SimpleNamespace
import numpy as np
import torch
from scipy.sparse import csr_matrix
from hamgnn.emc import Response, bloch_delta
from hamgnn.emc.sparse import export_sparse


def projected_csr(path, k, q, site):
    info = np.load(path / "mat_info_sc.npy", allow_pickle=True).item()
    payload = np.load(path / "grad_mat_sparse.npy", allow_pickle=True).item()
    pos = info["cell_shift_array"]
    n = int(info["ao_mask"].sum())
    out = np.zeros((n,n), complex)
    for (i,j,s), values in payload.items():
        if site == s:
            x = csr_matrix(values, shape=(n,n))
            out += x.toarray() * np.exp(2j*np.pi*(pos[j]@k-pos[i]@(k+q)))
    return out


def bloch(response, mask, k, q, atom, spin):
    t = response.coefficient(atom, q, spin).detach().numpy()
    ind = np.cumsum(mask).reshape(mask.shape)-1
    h = np.zeros((mask.sum(), mask.sum()), complex)
    for i, j, r, x in zip(response.left, response.right, response.shift.numpy(), t):
        l, b = mask[int(i)], mask[int(j)]
        h[np.ix_(ind[int(i),l],ind[int(j),b])] += x[np.ix_(l,b)] * np.exp(2j*np.pi*r@k)
    return h


class TestResponse(unittest.TestCase):
    def test_incident_distance(self):
        # Two sites, three pairs of images including a translated self edge.
        data = SimpleNamespace(edge_index=torch.tensor([[0,1,0,1,0,0],[1,0,1,0,0,0]]),
                               cell_shift=torch.tensor([[x,0,0] for x in [0,0,1,-1,1,-1]]),
                               spin_length=torch.ones(2),spin_vec=torch.tensor([[0,0,1.],[0,0,-1.]]),
                               batch=torch.zeros(2,dtype=torch.long),
                               pos=torch.tensor([[0.,0.,0.],[1.,0.,0.]],dtype=torch.double))
        data.nbr_shift = 4*data.cell_shift
        rev = torch.tensor([1,0,3,2,5,4])
        on = torch.ones((2,1,1),dtype=torch.double)
        off = torch.ones((6,1,1),dtype=torch.double,requires_grad=True)
        def response(width):
            return Response.build(data,rev,on,off,on,off.detach(),.1,True,
                                  flip_y_sign=1,source_decay_bohr=width)
        plain = response(None)
        torch.testing.assert_close(plain.J,plain.W)
        x = response(3.)
        weights = np.exp(-(np.array([1.,1.,5.,5.,4.,4.])/3)**2)
        np.testing.assert_allclose(x.J.detach().flatten(),np.r_[1.,1.,weights],rtol=1.e-14)
        torch.testing.assert_close(plain.W,x.W)
        x.J.sum().backward()
        np.testing.assert_allclose(off.grad.flatten(),weights,rtol=1.e-14)
        move = torch.tensor([[0,0,0],[1,0,0]])
        a,b = data.edge_index
        data.pos += 4*move
        data.cell_shift += move[a]-move[b]
        data.nbr_shift = 4*data.cell_shift
        torch.testing.assert_close(x.J,response(3.).J)
        for width in [np.nan,-2.,0.,np.inf,True]:
            with self.assertRaisesRegex(ValueError,"source_decay_bohr"):
                response(width)

    def setUp(self):
        torch.manual_seed(12)
        a=torch.tensor([0,1,0,1,0,0])
        b=torch.tensor([1,0,1,0,0,0])
        t=torch.tensor([[0,0,0],[0,0,0],[1,0,1],[-1,0,-1],[1,0,0],[-1,0,0]])
        self.g=SimpleNamespace(z=torch.tensor([29,29]), batch=torch.zeros(2,dtype=torch.long),
            spin_length=torch.tensor([.42,.55],dtype=torch.double),
            spin_vec=torch.tensor([[0.,0.,1.],[0.,0.,-1.]],dtype=torch.double),
            pos=torch.zeros(2,3),cell=torch.eye(3),edge_index=torch.stack((a,b)),cell_shift=t,
            Son=torch.eye(2).repeat(2,1,1))
        self.inputs=[torch.tensor([1,0,3,2,5,4])]+[
            torch.randn(m,2,2,dtype=torch.double,requires_grad=True) for m in (2,6,2,6)]
        self.r=Response.build(self.g,*self.inputs,0.2,True)
        self.q=np.array([.31,.18,-.22])
        self.k=np.array([.17,.01,.37])

    def test_spin_derivative(self):
        r=self.r
        for atom in [0,1]:
            for axis in [0,1]:
                y=[]
                h=1e-5
                for angle in [-h,h]:
                    d=self.g.spin_vec.clone()
                    d[atom,axis]=d[atom,2]*np.sin(angle)
                    d[atom,2]*=np.cos(angle)
                    r.direction=d
                    y.append(r.spin_blocks(False).reshape(-1,2,2,2,2))
                dH=(y[1]-y[0])/(2*h)
                exact=r.coefficient(atom)*self.g.spin_vec[atom,2]*r.length[atom]
                torch.testing.assert_close(dH[:,0,:,1,:],exact.to(dH)*(1 if axis==0 else -1j),
                                           rtol=1e-9,atol=1e-10)
        y[0].abs().sum().backward()
        for x in self.inputs[1:]:
            self.assertTrue(torch.isfinite(x.grad).all() and x.grad.norm()>0)

    def test_periodic(self):
        r=self.r
        v=torch.tensor([.3,-.4],dtype=torch.double)
        original=r.contract(v)
        fields = [r.coefficient(atom, self.q) for atom in range(2)]
        t=torch.tensor([[3,-1,0],[-1,1,2]])
        r.shift=r.shift+t[r.right]-t[r.left]
        torch.testing.assert_close(original,r.contract(v))
        for atom in [0,1]:
            h=r.coefficient(atom,self.q)
            gauge = torch.exp(2j*torch.pi*((t[atom]-t[r.left]).double() @ torch.tensor(self.q)))
            torch.testing.assert_close(h, fields[atom] * gauge[:, None, None])
            p=torch.exp(2j*torch.pi*(r.shift.double()@torch.tensor(self.q)))
            torch.testing.assert_close(h,p[:,None,None]*h[r.reverse].transpose(1,2))
            torch.testing.assert_close(h.conj(),r.coefficient(atom,-self.q))

    def test_archive(self):
        with torch.no_grad():
            tmp=mkdtemp(prefix="response_")
            file=Path(tmp)/"fields.npz"
            self.r.save(file,self.g)
            with self.assertRaises(FileExistsError):
                self.r.save(file,self.g)
            r=Response.load(file)
            torch.testing.assert_close(self.r.spin_blocks(True),r.spin_blocks(True))
            dest=Path(tmp)/"qtrans"
            export_sparse(file,dest,threshold=0.)
            for atom in [0,1]:
                ref=bloch(r,np.ones((2,2),bool),self.k,self.q,atom,float(r.length[atom])/2)
                np.testing.assert_allclose(bloch_delta(file,self.k,self.q,atom),ref,atol=1e-13)
                np.testing.assert_allclose(projected_csr(dest,self.k,self.q,atom),ref,atol=1e-13)
                np.testing.assert_allclose(projected_csr(dest,self.k+self.q,-self.q,atom).conj().T,ref,atol=1e-13)

    def test_mask_and_invalid_edges(self):
        r=Response.build(self.g,*self.inputs,.5,True)
        with self.assertRaises(ValueError):
            r.coefficient(0)
        self.g.cell_shift[2,0]+=1
        with self.assertRaises(ValueError):
            Response.build(self.g,*self.inputs,.2,True)


    def test_spinor_no_labels(self):
        """A blind prediction includes H0 once; the response is unchanged."""
        from hamgnn.emc.response import spin_hamiltonian
        head = SimpleNamespace(nao_max=2, add_H0=False, collinear_spin=False,
                               concatenate_hamiltonians_by_crystal=lambda _, a, b: torch.cat([a, b]))
        on = torch.arange(8, dtype=torch.double).reshape(2, 4)
        off = torch.randn(6, 4, dtype=torch.double)
        scalar = torch.cat((on, off)).reshape(-1, 2, 2)
        direction = self.r.direction.clone()

        def predict():
            return spin_hamiltonian(head, self.g, self.r, on, off, True)["hamiltonian"]

        bare = predict()
        self.g.Hon = self.g.iHon = self.g.Hoff = self.g.iHoff = torch.tensor(float("nan"))
        torch.testing.assert_close(bare, predict())
        head.add_H0 = True
        with self.assertRaisesRegex(ValueError, "Hon0"):
            predict()
        h0 = torch.kron(torch.eye(2, dtype=scalar.dtype), scalar).flatten(1)
        self.g.Hon0, self.g.Hoff0 = h0.split((2, 6))
        self.g.iHon0, self.g.iHoff0 = torch.zeros_like(h0).split((2, 6))
        full = predict()
        torch.testing.assert_close(full-bare, torch.cat([h0, torch.zeros_like(h0)]))
        head.collinear_spin = True
        self.g.Hon0 = on[:, None].expand(-1, 2, -1)
        self.g.Hoff0 = off[:, None].expand(-1, 2, -1)
        spinor = full[:8].reshape(8, 2, 2, 2, 2)
        diagonal = torch.stack([spinor[:, i, :, i, :] for i in (0, 1)], dim=1)
        torch.testing.assert_close(predict(), diagonal.flatten(2))
        torch.testing.assert_close(direction, self.r.direction)

    def test_explicit_finite_q_source_sum(self):
        """Sum left/right incident terms independently, before Hermitian projection."""
        r = self.r
        for source in (0, 1):
            raw = torch.zeros_like(r.W, dtype=torch.complex128)
            for e, (a, b, shift) in enumerate(zip(r.left, r.right, r.shift)):
                for j, (u, v, t) in enumerate(zip(r.left, r.right, r.shift)):
                    if a == u and v == source:
                        raw[e] += r.J[j] * r.W[e] * np.exp(2j*np.pi*self.q@t.numpy())
                    if b == v and u == source and not (e == j and e < 2):
                        raw[e] += r.J[j] * r.W[e] * np.exp(2j*np.pi*self.q@(shift-t).numpy())
            phase = np.exp(2j*np.pi*r.shift.numpy()@self.q)
            reverse = raw[r.reverse].transpose(1, 2)*torch.from_numpy(phase)[:, None, None]
            spin = float(r.length[source])/2
            torch.testing.assert_close(r.coefficient(source, self.q, spin), raw+reverse)
