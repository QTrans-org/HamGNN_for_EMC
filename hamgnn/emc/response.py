"""Periodic no-SOC spin response. All lattice translations are integer row vectors.

An electronic edge (i, j, R) starts at i in cell 0. A left incident
edge (i, b, T) samples (b,T), a right incident edge (a,j,T) samples
(a,R-T). On-site self terms occur only once. Fixed mask, fixed geometry.
"""
from dataclasses import dataclass
from pathlib import Path
import re
import numpy as np
import torch


@dataclass
class Response:
    J: torch.Tensor
    W: torch.Tensor
    left: torch.Tensor
    right: torch.Tensor
    reverse: torch.Tensor
    shift: torch.Tensor
    active: torch.Tensor
    length: torch.Tensor
    direction: torch.Tensor
    use_length: bool
    flip_y_sign: int = -1

    @classmethod
    def build(cls, data, inverse, jon, joff, won, woff, threshold, use_length, *, flip_y_sign=-1,
              source_decay_bohr=None):
        if flip_y_sign not in (-1,1):
            raise ValueError("Expected +/-1 for the upper spin-flip imaginary coefficient")
        n = len(jon)
        ids = torch.arange(n, device=jon.device)
        a, b = data.edge_index
        r = data.cell_shift
        length = data.spin_length.reshape(-1).to(jon)
        direction = data.spin_vec.to(jon)
        if length.numel() != n or direction.shape != (n, 3):
            raise ValueError("Expected one spin length and direction per atom")
        if not torch.isfinite(length).all() or (length < 0).any() or not np.isfinite(threshold) or threshold < 0:
            raise ValueError("Invalid spin lengths or threshold")
        active = length > threshold
        if not torch.isfinite(direction).all() or not torch.allclose(
                direction[active].norm(dim=1), torch.ones_like(length[active]), atol=2e-4):
            raise ValueError("Magnetic directions must be unit vectors")
        if r.shape != (len(a), 3) or not torch.equal(r, r.long()):
            raise ValueError("cell_shift must contain integer lattice translations")
        if ((inverse < 0).any() or (inverse >= len(a)).any()
                or not torch.equal(inverse[inverse], torch.arange(len(a), device=a.device))
                or not torch.equal(a[inverse], b) or not torch.equal(r[inverse], -r)
                or not torch.equal(data.batch[a], data.batch[b])):
            raise ValueError("Expected paired directed edges (i,j,R) and (j,i,-R)")
        if ((a == b) & (r == 0).all(dim=1)).any():
            raise ValueError("On-site self term duplicated in edge_index")
        if source_decay_bohr is not None:
            # Optional locality prior on the magnetic incident edges, not on W.
            # Use the physical displacement, including all periodic images.
            if (isinstance(source_decay_bohr,bool) or not np.isfinite(source_decay_bohr)
                    or source_decay_bohr<=0):
                raise ValueError("source_decay_bohr must be finite and strictly positive")
            displacement = getattr(data,"emc_displacement",None)
            if displacement is None:
                displacement = data.pos[b] + data.nbr_shift - data.pos[a]
            if displacement.shape!=(len(a),3) or not torch.isfinite(displacement).all():
                raise ValueError("Invalid periodic displacement for magnetic source")
            factor = torch.exp(-(displacement/source_decay_bohr).square().sum(dim=1))
            joff = joff*factor.to(joff)[:,None,None]
        return cls(torch.cat((jon, joff)), torch.cat((won, woff)), torch.cat((ids, a)),
                   torch.cat((ids, b)), torch.cat((ids, n + inverse)),
                   torch.cat((r.new_zeros(n, 3), r)).long(), active, length, direction, use_length,
                   flip_y_sign)

    def contract(self, values, q=None):
        """Return projected blocks for one scalar field. q is fractional, phase +2πi."""
        n = self.length.numel()
        if values.shape != (n,):
            raise ValueError("Expected one scalar per atom")
        v = values * self.active
        phase = 1
        back = 1
        if q is not None:
            angle = (self.shift.to(self.J) @ torch.as_tensor(q, device=self.J.device,
                                                            dtype=self.J.dtype)) * (2 * torch.pi)
            phase = torch.polar(torch.ones_like(angle), angle)[:, None, None]
            back = phase.conj()
        # The J fields are real shell coefficients. Do not mask their intermediate
        # AO slots by the source atom: the external electronic pair is masked by W.
        l = self.J * v[self.right, None, None] * phase
        r = self.J * v[self.left, None, None] * back
        shape = (n,) + self.J.shape[1:]
        l = l.new_zeros(shape).index_add_(0, self.left, l)
        r = r.new_zeros(shape).index_add_(0, self.right, r)
        h = l[self.left] + r[self.right] * phase
        h = torch.cat((h[:n] - self.J[:n] * v[:, None, None], h[n:])) * self.W
        # Transpose the real-space blocks before Fourier transformation.
        # At finite q the reverse left endpoint is in cell R, not cell zero.
        return (h + phase * h[self.reverse].transpose(-2, -1)) * 0.5

    def spin_blocks(self, collinear):
        m = self.direction * self.length[:, None] if self.use_length else self.direction
        z = self.contract(m[:, 2])
        if collinear:
            if (m[self.active, :2].abs() > 1e-5).any():
                raise ValueError("Transverse spins require collinear_spin=False")
            return torch.stack((z, -z), dim=1).flatten(2)
        x, y = self.contract(m[:, 0]), self.contract(m[:, 1])
        # ABACUS 3.10.1/beta3 uses +iY. Beta14/beta15 and OpenMX use -iY.
        flip = torch.complex(x, self.flip_y_sign*y)
        return torch.cat((torch.cat((z, flip), dim=2),
                          torch.cat((flip.conj(), -z), dim=2)), dim=1).flatten(1)

    def coefficient(self, source, q=None, spin=None):
        """dH/dM (or dH/dn in direction mode). Pass S to obtain Δ per spin."""
        if source < 0 or source >= len(self.active) or not self.active[source]:
            raise ValueError("Source is outside the magnetic mask")
        v = self.length.new_zeros(self.length.shape)
        v[source] = 1.
        if spin is not None:
            if not np.isfinite(spin) or spin <= 0:
                raise ValueError("S must be positive")
            v[source] = (self.length[source] if self.use_length else 1.) / spin
        return self.contract(v, q)

    def save(self, path, data, *, provenance=""):
        """Lossless factorized archive for one graph. Never overwrite a previous export."""
        if data.batch.max().item() != 0:
            raise ValueError("Export one crystal at a time")
        if not self.active.any():
            raise ValueError("Empty magnetic mask: check spin_length and minMagneticMoment")
        mask = data.Son.reshape(len(data.z), self.J.size(-1), -1).diagonal(dim1=1, dim2=2) > 0.1
        fields = {k: v.detach().cpu().numpy() for k, v in vars(self).items() if torch.is_tensor(v)}
        for name in ("image_shift", "basis_hash", "z_valence", "nelec"):
            value = getattr(data, name, None)
            if torch.is_tensor(value):
                fields[name] = value.detach().cpu().numpy()
        for k, v in dict(z=data.z, pos=data.pos, cell=data.cell.reshape(3, 3),
                         sources=self.active.nonzero().flatten(), ao_mask=mask).items():
            fields[k] = v.detach().cpu().numpy()
        if not all(np.isfinite(x).all() for x in fields.values()):
            raise ValueError("Cannot export nonfinite arrays")
        with Path(path).open("xb") as stream:
            np.savez(stream, **fields, use_length=self.use_length, flip_y_sign=self.flip_y_sign,
                     schema="hamgnn-emc-1",
                     energy="Ha", length_unit="Bohr", moment="mu_B", provenance=provenance)

    @classmethod
    def load(cls, path):
        with np.load(path, allow_pickle=False) as f:
            if f["schema"].item() != "hamgnn-emc-1":
                raise ValueError("Unknown EMC format")
            sign = f["flip_y_sign"].item() if "flip_y_sign" in f else -1
            if sign not in (-1,1):
                raise ValueError("Invalid upper spin-flip convention")
            tensors = {k:torch.from_numpy(f[k]) for k in cls.__annotations__
                       if k not in ("use_length","flip_y_sign")}
            return cls(**tensors,use_length=bool(f["use_length"].item()),flip_y_sign=sign)


def bloch_delta(archive, k, q, source, spin=None):
    """One dense spatial AO Δ(k,q) in Ha/spin, initial k and final k+q.

    Use an atom ID, not the ordinal in the source list. Both momenta are
    fractional. No magnon polarization or basis-position phase is included.
    Intended for diagnostics at individual points with trusted archives.
    """
    k, q = np.asarray(k, dtype=float), np.asarray(q, dtype=float)
    if k.shape != (3,) or q.shape != (3,) or not np.isfinite([k, q]).all():
        raise ValueError("Expected two finite reduced three-vectors")
    r = Response.load(archive)
    with np.load(archive, allow_pickle=False) as f:
        mask = f["ao_mask"]
        if f["energy"].item() != "Ha" or mask.dtype != bool:
            raise ValueError("Expected an archive in Ha with a Boolean AO mask")
    if not isinstance(source, (int, np.integer)) or not 0 <= source < len(mask):
        raise ValueError("Expected a zero-based atom index")
    r.J, r.W, r.length = r.J.double(), r.W.double(), r.length.double()
    if spin is None:
        spin = float(r.length[source]) / 2
    blocks = r.coefficient(source, q, spin).numpy()
    phase = np.exp(2j*np.pi*(r.shift.numpy() @ k))
    bounds = np.r_[0, mask.sum(axis=1).cumsum()]
    slices = [slice(i,j) for i,j in zip(bounds, bounds[1:])]
    out = np.zeros((bounds[-1], bounds[-1]), dtype=complex)
    for i, j, p, block in zip(r.left.numpy(), r.right.numpy(), phase, blocks):
        out[slices[i], slices[j]] += p * block[np.ix_(mask[i], mask[j])]
    return out


SHELLS = {"s": (0, 1, 3), "p": (3, 3, 3), "d": (12, 5, 2), "f": (22, 7, 1)}


def slots_for_pao(pao: str) -> list[int]:
    """Map an OpenMX PAO descriptor to the active AO slots before spin doubling."""
    if not isinstance(pao, str):
        raise ValueError(f"Expected a PAO string, got {pao!r}.")
    name = pao.rsplit("-", 1)[-1].lower()
    parts = re.findall(r"([spdf])([1-9][0-9]*)", name)
    if not parts or "".join(k + v for k, v in parts) != name:
        raise ValueError(f"Unsupported PAO format {pao!r}. Expected e.g. La8.0-s3p3d2f1.")
    slots = []
    for key, count in parts:
        start, width, maximum = SHELLS[key]
        if int(count) > maximum or (slots and start <= slots[-1]):
            raise ValueError(f"PAO {pao!r} does not fit the ordered s3p3d2f1 layout.")
        slots.extend(range(start, start + width * int(count)))
    return slots


def spin_hamiltonian(head, data, response, onsite, offsite, return_response):
    """Assemble unshifted predictions without reading any reference labels."""
    def concatenate(on, off):
        return head.concatenate_hamiltonians_by_crystal(data, on, off)

    if getattr(head, "fixed_geometry", False):
        if head.add_H0:
            raise ValueError("Cannot combine a fixed training background and H0")
        onsite, offsite = data.fixed_even_on, data.fixed_even_off

    n = head.nao_max
    magnetic = response.spin_blocks(head.collinear_spin)
    on, off = magnetic.split((len(onsite), len(offsite)))

    def combine(scalar, spin, name):
        if head.collinear_spin:
            block = scalar.reshape(len(spin), 1, n*n) + spin
        else:
            spinor = spin.view(len(spin), 2, n, 2, n)
            block = spinor.clone()
            for axis in (0, 1):
                block[:, axis, :, axis, :] += scalar.reshape(len(spin), n, n)
            block = block.flatten(1)
        if head.add_H0:
            reference = getattr(data, "H" + name + "0", None)
            if reference is None or reference.shape != block.shape:
                raise ValueError(f"Missing or incorrectly shaped H{name}0")
            if not head.collinear_spin:
                imag = getattr(data, "iH" + name + "0", None)
                if imag is None or imag.shape != block.shape:
                    raise ValueError(f"Missing or incorrectly shaped iH{name}0")
                reference = torch.complex(reference, imag)
            block = block + reference
        return block

    h = concatenate(combine(onsite, on, "on"), combine(offsite, off, "off"))
    result = {"band_energy": None, "wavefunction": None}
    if head.collinear_spin:
        result["hamiltonian"] = h
    else:
        result.update(hamiltonian_real=h.real, hamiltonian_imag=h.imag,
                      hamiltonian=torch.cat((h.real, h.imag)))
    if return_response:
        result["response"] = response
    return result
