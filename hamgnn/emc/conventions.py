"""Versioned ABACUS LCAO conventions for no-SOC EMC spin matrices.

Keep each graph in its native convention so that independent band checks use
the actual matrix at k, not a complex-conjugated matrix at -k.
"""
import json
import re

_RE = re.compile(r"\bABACUS(?:\s+version\s*:?)?\s+v?(\d+\.\d+\.\d+(?:-beta\.?\d+)?)\b",re.I)
CURRENT = ("3.11.0-beta14","3.11.0-beta15")


def version(text):
    ids = {x.lower().replace("beta.","beta") for x in _RE.findall(text)}
    if len(ids)>1:
        raise ValueError(f"Mixed ABACUS versions: {sorted(ids)}")
    return next(iter(ids),None)


def sign_for_version(release):
    """Return s in H(up,down)=X+s*i*Y relative to this release's Mulliken vectors."""
    if release in CURRENT:
        return -1
    if release is None or release=="3.11.0-beta3" or release.startswith("3.10."):
        return 1
    raise ValueError(f"Unvalidated ABACUS release {release}: verify the spinor and Mulliken y conventions")


def settings_sign(settings):
    """Read the sign from the DFT identity shared by graphs, config and weights."""
    dft = (settings or {}).get("dft",{})
    sign = dft.get("flip_y_sign",1)
    if type(sign) is not int or sign!=sign_for_version(dft.get("abacus_version")):
        raise ValueError("ABACUS version and spin convention disagree")
    return sign


def graph_sign(graph):
    """Both PyG Data objects and HDF5 groups may carry this metadata."""
    attrs = graph.attrs if hasattr(graph,"attrs") and not callable(graph.attrs) else graph
    dft = json.loads(attrs.get("emc_dft","{}"))
    origin = json.loads(attrs.get("abacus_origin","{}"))
    sign = settings_sign({"dft":dft})
    if origin.get("nspin")==2 and dft.get("gga_grad",0)!=0:
        raise ValueError("A two-channel ABACUS reference cannot represent nonzero spinor gga_grad")
    if (origin.get("flip_y_sign",sign)!=sign or
            ("version" in origin and sign_for_version(origin["version"])!=sign) or
            ("abacus_version" in dft and origin.get("version")!=dft["abacus_version"])):
        raise ValueError("ABACUS graph has inconsistent spin-convention metadata")
    return sign


def hsr_format(params):
    """Normalize the text CSR flag and its legacy alias. Explicit out_hsr wins."""
    if "out_hsr" in params:
        return int(params["out_hsr"])
    legacy = str(params.get("out_mat_hs2",0)).lower().strip(".")
    if legacy in ("0","f","false"):
        return 0
    if legacy in ("1","t","true"):
        return 1
    raise ValueError(f"Invalid out_mat_hs2={legacy}")


def hsr_options(params,release,modern):
    """Request native text H/S without leaving a higher-priority option disabled."""
    if release in CURRENT or "out_hsr" in params:
        return {"out_hsr":"1 12"}
    return {"out_mat_hs2":"1 12" if modern else "1"}
