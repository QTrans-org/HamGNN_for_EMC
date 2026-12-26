"""Validate one finished beta14/15 SCF, independent of matrix and spin checks."""
import json
import math
from pathlib import Path
import re

# The real beta14 running_scf.log writes six significant digits.
PRINT_RTOL = 5.1e-6


def charge_record(path,log,options):
    """Prefer unrounded DRHO. Do not use the nullable scf_converge flag or JSON magnetism."""
    if len(re.findall(r"^\s*Finish\s+Time\s*:",log,re.M))!=1:
        raise ValueError("Require one completed SCF log")
    try:
        tolerance = float(options["scf_thr"])
    except (KeyError,ValueError,TypeError) as error:
        raise ValueError("Need actual scf_thr from INPUT.info or INPUT") from error
    if not math.isfinite(tolerance) or tolerance<=0:
        raise ValueError("Invalid SCF density threshold")
    values = re.findall(r"^[ \t]*Electron density deviation\s*=[ \t]*(\S*)",log,re.M)
    if not values:
        raise ValueError("No final Electron density deviation in running_scf.log")
    try:
        printed = float(values[-1])
    except ValueError as error:
        raise ValueError("Unreadable final log DRHO") from error
    if not math.isfinite(printed) or printed<0:
        raise ValueError("Invalid final log DRHO")
    drho,source = printed,"running_scf.log"
    file = Path(path)/"abacus.json"
    if file.is_file():
        try:
            frame, = json.loads(file.read_text())["output"]
            steps = frame["scf"]
            exact = steps[-1]["drho"]
            if type(exact) not in (int,float):
                raise ValueError("Expected a numeric DRHO")
            drho = float(exact)
        except (IndexError,KeyError,TypeError,ValueError,OverflowError) as error:
            raise ValueError("Require one complete SCF in abacus.json with a numeric final DRHO") from error
        if len(steps)!=len(values) or not math.isfinite(drho) or drho<0 or not math.isclose(
                drho,printed,rel_tol=PRINT_RTOL,abs_tol=0.):
            raise ValueError("Inconsistent step count or final DRHO in abacus.json and running_scf.log")
        source = "abacus.json"
    normal = len(re.findall(r"#SCF IS CONVERGED#",log,re.I))==1
    rejected = re.search(r"convergence has not been achieved|SCF IS NOT CONVERGED",log,re.I)
    return dict(iteration=len(values),drho=drho,drho_source=source,drho_log=printed,
                scf_thr_value=tolerance,charge_converged=bool(normal and not rejected and drho<tolerance))
