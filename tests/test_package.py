"""The package imports cleanly, without optional heavy dependencies or global side effects."""

import sys

import matplotlib


def test_import_has_no_side_effects():
    before = dict(matplotlib.rcParams)
    import desperate.functions  # noqa: F401

    changed = {k for k in before if matplotlib.rcParams[k] != before[k]}
    assert not changed, f"importing desperate changed matplotlib settings: {changed}"
    assert "cvxpy" not in sys.modules and "pandas" not in sys.modules


def test_old_names_are_the_new_functions():
    from desperate import cpmg, functions, io, processing

    assert functions.loadfid is io.load_fid
    assert functions.loadfid2 is io.load_ser
    assert functions.freqaxis is io.freq_axis_f2
    assert functions.freqaxis1 is io.freq_axis_f1
    assert functions.phase is processing.phase
    # the original coadd and coaddgen stay as they were; cpmg.coadd is the merged one
    assert functions.coadd is not cpmg.coadd and callable(functions.coaddgen)


def test_every_original_function_is_still_available():
    from desperate import functions

    original = """loadfid loadfid2 get_group freqaxis freqaxis1 autozero gauss em wurst nearest contour fft
    fft2 fmc peakp mesh phase mphase autophase coadd coaddgen mqproc fiso T2fit SRfit snr PCA cadzow
    plot2 plot2_inv corr_mls region_spec tsepsyche simJ rmea1d Lcurve xcot_root pore_sph rmea2d""".split()
    missing = [n for n in original if not hasattr(functions, n)]
    assert not missing
