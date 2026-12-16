"""Every function under its original name, so code written for functions.py keeps working.

New code can import from the topic modules instead, e.g. from desperate.processing import phase.
"""

from .io import (  # noqa: F401
    load_fid as loadfid,
    load_ser as loadfid2,
    get_group,
    freq_axis_f2 as freqaxis,
    freq_axis_f1 as freqaxis1,
)
from .processing import (  # noqa: F401
    autozero,
    gauss,
    em,
    wurst,
    nearest,
    fft,
    fft2,
    fmc,
    peakp,
    phase,
    autophase,
    snr,
    region_spec,
    baseline_poly,
)
from .cpmg import (  # noqa: F401
    coadd,
    coaddgen,
    T2fit,
    SRfit,
    corr_mls,
)
from .denoise import (  # noqa: F401
    PCA,
    cadzow,
)
from .relaxation import (  # noqa: F401
    rmea1d,
    Lcurve,
    xcot_root,
    pore_sph,
    rmea2d,
)
from .mqmas import (  # noqa: F401
    mqproc,
    fiso,
)
from .pureshift import (  # noqa: F401
    tsepsyche,
)
from .simulate import (  # noqa: F401
    simJ,
)
from .plotting import (  # noqa: F401
    contour,
    mesh,
    plot2,
    plot2_inv,
    mphase,
)
