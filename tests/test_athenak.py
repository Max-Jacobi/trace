"""
Tests for the AthenaK spherical-grid VTK reader and file handler.

The synthetic-file tests build small AthenaK-layout ``.vtk`` files from
scratch, so they run anywhere.  ``TestRealFiles`` additionally checks the
reader against a real AthenaK dump if one is present at
``ATHENAK_SAMPLE_DIR`` (set below), and is skipped otherwise.
"""

import os

import numpy as np
from src.utils import densitization_factor
import pytest

from src.athenak import (
    FIELD_MAP,
    AthenaKFileHandler,
    _build_key_specs,
    header_rad_transform,
    polar_axis,
    read_grid,
    resolve_rad_transform,
    scan_vtk,
)
from src.interpolators.base import node_edges
from src.utils import fill_spherical_ghosts
from src.interpolators import PchipInterpolator3D

ATHENAK_SAMPLE_DIR = os.environ.get(
    "ATHENAK_SAMPLE_DIR",
    os.path.expanduser(
        "~/Documents/Projects/athenaK_tracers/sph_example_files/"
        "Comp_DD2NQTtab_n128_b4097_BH8_NS8_MBH4.3_MNS1.6_d40_3e15G_intdip_M1"
    ),
)


# The two polar grid conventions the reader must handle: what AthenaK
# writes today, and the cell-centred uniform-theta grid we are asking for.
CONVENTIONS = ["mu_node", "theta_cell"]


def radial_grid(n_r, r_min, r_max, spacing="linear", r_scale=None):
    """The radii AthenaK's ParseRadii builds for r_spacing = ``spacing``."""
    f = np.linspace(0.0, 1.0, n_r)
    if spacing == "linear":
        return r_min + (r_max - r_min) * f
    if spacing == "log":
        return r_min * (r_max / r_min) ** f
    if spacing == "sinh":
        x0, x1 = np.arcsinh(r_min / r_scale), np.arcsinh(r_max / r_scale)
        return r_scale * np.sinh(x0 + (x1 - x0) * f)
    raise ValueError(spacing)


def athenak_grid(n_r=12, n_th=10, n_ph=16, r_min=10.0, r_max=50.0,
                 convention="mu_node", spacing="linear", r_scale=None):
    """Return the (r, theta, phi) axes of an AthenaK-style spherical grid."""
    r = radial_grid(n_r, r_min, r_max, spacing, r_scale)
    if convention == "mu_node":
        # uniform in cos(theta), poles included, theta descending
        th = np.arccos(np.linspace(-1.0, 1.0, n_th))
        ph = np.arange(n_ph) * (2 * np.pi / n_ph)
    elif convention == "theta_cell":
        # uniform in theta, cell-centred, theta ascending, phi cell-centred
        th = (np.arange(n_th) + 0.5) * (np.pi / n_th)
        ph = (np.arange(n_ph) + 0.5) * (2 * np.pi / n_ph)
    else:
        raise ValueError(convention)
    return r, th, ph


def write_athenak_vtk(path, r, th, ph, time, fields, header=" r_spacing=linear"):
    """
    Write one AthenaK-layout legacy binary VTK file.

    ``fields`` maps scalar name -> array of shape ``(n_r, n_th, n_ph)``;
    ``header`` is appended to the ``# AthenaK data`` line; the default
    matches the linear grid :func:`athenak_grid` builds by default.
    """
    n_r, n_th, n_ph = len(r), len(th), len(ph)
    # File order is phi slowest, r fastest.
    pts = np.empty((n_ph, n_th, n_r, 3), dtype=">f4")
    pts[..., 0] = r[None, None, :]
    pts[..., 1] = th[None, :, None]
    pts[..., 2] = ph[:, None, None]

    with open(path, "wb") as f:
        f.write(b"# vtk DataFile Version 3.0\n")
        f.write(f"# AthenaK data at time={time} cycle=0 nradii={n_r}{header}\n".encode())
        f.write(b"BINARY\nDATASET STRUCTURED_GRID\n")
        f.write(f"DIMENSIONS {n_r} {n_th} {n_ph}\n".encode())
        f.write(f"POINTS {n_r * n_th * n_ph} float\n".encode())
        f.write(pts.tobytes())
        f.write(b"\nFIELD FieldData 2\n")
        f.write(b"TIME 1 1 float\n")
        f.write(np.array([time], dtype=">f4").tobytes())
        f.write(b"\nRADII 1 %d float\n" % n_r)
        f.write(np.asarray(r, dtype=">f4").tobytes())
        f.write(f"\nPOINT_DATA {n_r * n_th * n_ph}\n".encode())
        for name, values in fields.items():
            f.write(f"SCALARS {name} float 1\nLOOKUP_TABLE default\n".encode())
            # (n_r, n_th, n_ph) -> file order (n_ph, n_th, n_r)
            f.write(np.asarray(values, dtype=">f4").transpose(2, 1, 0).tobytes())
            f.write(b"\n")


def sample_field(r, th, ph, seed=0):
    """A smooth, non-separable field on the (r, theta, phi) grid."""
    R, TH, PH = np.meshgrid(r, th, ph, indexing="ij")
    x = R * np.sin(TH) * np.cos(PH)
    y = R * np.sin(TH) * np.sin(PH)
    z = R * np.cos(TH)
    return 1.0 + seed + 0.01 * x + 0.02 * y + 0.03 * z + 1e-4 * x * y


def make_dataset(tmp_path, times, keys=("dens",), n_r=12, n_th=10, n_ph=16,
                 convention="mu_node", r_min=10.0, r_max=50.0, spacing="linear",
                 r_scale=None, header=None):
    """
    Write one file per (time, key), the way AthenaK splits its output.

    ``header`` overrides the r_spacing/r_scale tokens written for ``spacing``;
    pass ``""`` for an old-style header without them.
    """
    r, th, ph = athenak_grid(n_r, n_th, n_ph, r_min, r_max, convention, spacing, r_scale)
    if header is None:
        header = f" r_spacing={spacing}"
        if r_scale is not None:
            header += f" r_scale={r_scale!r}"
    for i_t, time in enumerate(times):
        for key in keys:
            write_athenak_vtk(
                tmp_path / f"bhns.{key}.{i_t:05d}.vtk", r, th, ph, time,
                {key: sample_field(r, th, ph, seed=hash(key) % 7) * (1 + 0.1 * i_t)},
                header=header,
            )
    return r, th, ph


class TestScanVtk:
    def test_reads_header_and_grid(self, tmp_path):
        r, th, ph = athenak_grid()
        path = str(tmp_path / "a.vtk")
        write_athenak_vtk(path, r, th, ph, 42.0, {"dens": sample_field(r, th, ph)})

        info = scan_vtk(path)
        assert info["dims"] == (len(r), len(th), len(ph))
        assert info["time"] == 42.0
        assert set(info["scalars"]) == {"dens"}

        r_out, th_out, ph_out = read_grid(path, info)
        np.testing.assert_allclose(r_out, r, rtol=1e-6)
        np.testing.assert_allclose(th_out, th, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(ph_out, ph, rtol=1e-5, atol=1e-6)

    def test_multiple_scalars_keep_their_offsets(self, tmp_path):
        """A scalar written after another must still be addressable."""
        r, th, ph = athenak_grid()
        path = str(tmp_path / "b.vtk")
        f0 = sample_field(r, th, ph, seed=0)
        f1 = sample_field(r, th, ph, seed=3)
        write_athenak_vtk(path, r, th, ph, 1.0, {"weights": f0, "dens": f1})

        info = scan_vtk(path)
        assert list(info["scalars"]) == ["weights", "dens"]
        from src.athenak import read_block
        offset, dtype = info["scalars"]["dens"]
        got = read_block(path, offset, f1.size, dtype).reshape(f1.shape[::-1]).transpose(2, 1, 0)
        np.testing.assert_allclose(got, f1, rtol=1e-6)

    def test_rejects_non_vtk(self, tmp_path):
        path = tmp_path / "junk.vtk"
        path.write_bytes(b"# vtk DataFile Version 3.0\n# nope\nBINARY\n")
        with pytest.raises(ValueError):
            scan_vtk(str(path))


class TestFillSphericalGhosts:
    @pytest.mark.parametrize("ng", [1, 3])
    @pytest.mark.parametrize("node_centred", [True, False])
    def test_interior_and_phi_periodicity(self, ng, node_centred):
        n_r, n_th, n_ph = 3, 8, 12
        ar = np.arange(n_r * n_th * n_ph, dtype=float).reshape(n_r, n_th, n_ph)
        buf = np.zeros((n_r, n_th + 2 * ng, n_ph + 2 * ng))
        fill_spherical_ghosts(buf, ar, ng, node_centred=node_centred)

        np.testing.assert_array_equal(buf[:, ng:-ng, ng:-ng], ar)
        # phi ghosts wrap around the full 2*pi range, in order
        np.testing.assert_array_equal(buf[:, ng:-ng, :ng], ar[:, :, -ng:])
        np.testing.assert_array_equal(buf[:, ng:-ng, -ng:], ar[:, :, :ng])

    @pytest.mark.parametrize("ng", [1, 3])
    def test_cell_centred_pole_ghosts_are_the_exact_continuation(self, ng):
        """
        For a cell-centred polar grid the mirror is the exact analytic
        continuation of a field smooth on the sphere, so the ghost rows must
        match it to machine precision -- for *every* ghost row, not just the
        middle one (which is what a reversed fill order would still get right).
        """
        n_th, n_ph = 16, 32
        d_th = np.pi / n_th
        th = (np.arange(n_th) + 0.5) * d_th
        ph = (np.arange(n_ph) + 0.5) * (2 * np.pi / n_ph)

        def f(t, p):
            return np.sin(t) * np.cos(p) + 0.5 * np.cos(t) + 0.25 * np.sin(t) ** 2 * np.sin(2 * p)

        TH, PH = np.meshgrid(th, ph, indexing="ij")
        buf = np.zeros((n_th + 2 * ng, n_ph + 2 * ng))
        fill_spherical_ghosts(buf, f(TH, PH), ng, node_centred=False)

        for k in range(1, ng + 1):
            th_lo = -(k - 0.5) * d_th                       # ghost below theta = 0
            th_hi = np.pi + (k - 0.5) * d_th                # ghost beyond theta = pi
            np.testing.assert_allclose(buf[ng - k, ng:-ng], f(-th_lo, ph + np.pi), atol=1e-12)
            np.testing.assert_allclose(buf[-ng + k - 1, ng:-ng],
                                       f(2 * np.pi - th_hi, ph + np.pi), atol=1e-12)

    @pytest.mark.parametrize("ng", [1, 3])
    def test_node_centred_pole_ghosts_mirror_the_row_inside(self, ng):
        """
        With a node on the pole the mirror source shifts by one row, since
        the pole row is its own mirror image.
        """
        n_r, n_th, n_ph = 2, 9, 10
        rng = np.random.default_rng(0)
        ar = rng.normal(size=(n_r, n_th, n_ph))
        ar[:, 0, :] = ar[:, 0, 0][:, None]    # poles are phi-independent
        ar[:, -1, :] = ar[:, -1, 0][:, None]
        buf = np.zeros((n_r, n_th + 2 * ng, n_ph + 2 * ng))
        fill_spherical_ghosts(buf, ar, ng, node_centred=True)

        for k in range(1, ng + 1):
            np.testing.assert_allclose(
                buf[:, ng - k, ng:-ng], np.roll(ar[:, k, :], n_ph // 2, axis=-1)
            )
            np.testing.assert_allclose(
                buf[:, -ng + k - 1, ng:-ng], np.roll(ar[:, -1 - k, :], n_ph // 2, axis=-1)
            )

    def test_axisymmetric_field_is_continuous_across_the_pole(self, ng=3):
        """
        For a field that only depends on mu, the pole ghosts must reproduce
        the field's own reflection -- no phi-roll artefact should survive.
        """
        n_r, n_th, n_ph = 1, 11, 8
        mu = np.linspace(-1, 1, n_th)
        ar = np.broadcast_to((1 - mu**2)[None, :, None], (n_r, n_th, n_ph)).copy()
        buf = np.zeros((n_r, n_th + 2 * ng, n_ph + 2 * ng))
        fill_spherical_ghosts(buf, ar, ng, node_centred=True)
        for k in range(1, ng + 1):
            np.testing.assert_allclose(buf[:, ng - k, ng:-ng], 1 - mu[k] ** 2)


class TestPolarAxis:
    def test_detects_mu_node_centred(self):
        th = np.arccos(np.linspace(-1, 1, 32))          # descending
        name, nodes, flip, node_centred = polar_axis(th)
        assert (name, flip, node_centred) == ("mu", False, True)
        np.testing.assert_allclose(nodes, np.linspace(-1, 1, 32), atol=1e-12)

    def test_detects_theta_cell_centred(self):
        th = (np.arange(32) + 0.5) * (np.pi / 32)        # ascending
        name, nodes, flip, node_centred = polar_axis(th)
        assert (name, flip, node_centred) == ("theta", False, False)
        np.testing.assert_allclose(nodes, th, atol=1e-12)

    def test_flags_reversed_storage_order(self):
        th = ((np.arange(32) + 0.5) * (np.pi / 32))[::-1]
        name, nodes, flip, node_centred = polar_axis(th)
        assert (name, flip) == ("theta", True)
        assert nodes[0] < nodes[-1]

    def test_rejects_a_grid_uniform_in_neither(self):
        th = np.sort(np.arccos(np.linspace(-1, 1, 32)) ** 1.3)
        with pytest.raises(ValueError, match="uniform in neither"):
            polar_axis(th)


class TestFileHandler:
    def _handler(self, directory, keys, **kwargs):
        return AthenaKFileHandler(
            interpolator=PchipInterpolator3D,
            directory=str(directory),
            keys=list(keys),
            n_cpu=1,
            files_per_step=2,
            interpolator_kwargs={"max_cache_size_GB": 0.05},
            **kwargs,
        )

    def test_groups_one_file_per_variable_into_one_timestep(self, tmp_path):
        make_dataset(tmp_path, times=[0.0, 10.0], keys=("dens", "temperature"))
        fh = self._handler(tmp_path, ["rho", "T"])
        try:
            np.testing.assert_allclose(fh.times, [0.0, 10.0])
            # one entry per time, each holding both single-variable files
            assert all(len(files) == 2 for files in fh.files)
        finally:
            fh.free_shared_memory()

    def test_missing_key_raises(self, tmp_path):
        make_dataset(tmp_path, times=[0.0, 10.0], keys=("dens",))
        with pytest.raises(KeyError, match="V_u_x"):
            self._handler(tmp_path, ["rho", "V_u_x"])

    @pytest.mark.parametrize("convention", CONVENTIONS)
    def test_interpolates_grid_points_exactly(self, tmp_path, convention):
        """
        Round-trip check: reading, reshaping, ghost-filling and interpolating
        must return the stored value at a grid point.  This is what catches
        an axis-order or transpose mistake, and it has to hold for either
        polar grid convention.
        """
        r, th, ph = make_dataset(tmp_path, times=[0.0, 10.0], keys=("dens",),
                                 convention=convention)
        expected = sample_field(r, th, ph, seed=hash("dens") % 7)

        fh = self._handler(tmp_path, ["rho"])
        try:
            fh.load_chunk(0, forward=True)
            interp = AthenaKFileHandler.setup_interpolator(
                {"rho": fh.shared_memory[0]["rho"]}, fh.extra_data
            )
            interp.load()

            # Interior grid points only: the radial PCHIP does not extrapolate.
            i_r, i_th, i_ph = np.meshgrid(
                np.arange(1, len(r) - 1), np.arange(1, len(th) - 1), np.arange(len(ph)),
                indexing="ij",
            )
            i_r, i_th, i_ph = i_r.ravel(), i_th.ravel(), i_ph.ravel()
            rr, tt, pp = r[i_r], th[i_th], ph[i_ph]
            coords = np.array([
                rr * np.sin(tt) * np.cos(pp),
                rr * np.sin(tt) * np.sin(pp),
                rr * np.cos(tt),
            ])
            got = interp(coords)[0]
            np.testing.assert_allclose(got, expected[i_r, i_th, i_ph], rtol=1e-4)
            interp.unload()
        finally:
            fh.free_shared_memory()

    def test_rejects_a_grid_uniform_in_neither_theta_nor_mu(self, tmp_path):
        """The interpolators index axis 1 uniformly, so this must not pass."""
        n_r, n_th, n_ph = 6, 8, 8
        r = np.linspace(10.0, 50.0, n_r)
        th = np.sort(np.arccos(np.linspace(-1, 1, n_th)) ** 1.3)
        ph = np.arange(n_ph) * (2 * np.pi / n_ph)
        write_athenak_vtk(
            str(tmp_path / "x.vtk"), r, th, ph, 0.0,
            {"dens": sample_field(r, th, ph)},
        )
        with pytest.raises(ValueError, match="uniform in neither"):
            self._handler(tmp_path, ["rho"])

    def test_cell_centred_theta_grid_is_accurate_at_the_pole(self, tmp_path):
        """
        The whole point of asking AthenaK for a cell-centred uniform-theta
        grid: near the pole a uniform-mu grid loses ~all its accuracy on a
        non-axisymmetric field, and a uniform-theta one does not.
        """
        n_r, n_th, n_ph = 6, 64, 64
        errors = {}
        for convention in CONVENTIONS:
            d = tmp_path / convention
            d.mkdir()
            r, th, ph = athenak_grid(n_r, n_th, n_ph, convention=convention)
            R, TH, PH = np.meshgrid(r, th, ph, indexing="ij")
            field = np.sin(TH) * np.cos(PH)           # m=1: the hard case
            for i_t, t in enumerate([0.0, 10.0]):
                write_athenak_vtk(str(d / f"a.{i_t}.vtk"), r, th, ph, t, {"dens": field})

            fh = self._handler(d, ["rho"])
            try:
                fh.load_chunk(0, forward=True)
                interp = AthenaKFileHandler.setup_interpolator(
                    {"rho": fh.shared_memory[0]["rho"]}, fh.extra_data
                )
                interp.load()
                # midway through the first cell off the pole, for each grid
                th_asc = np.sort(th)
                tq = 0.5 * th_asc[0] if th_asc[0] > 1e-12 else 0.5 * th_asc[1]
                pq, rq = 0.3, r[n_r // 2]
                coords = np.array([[rq * np.sin(tq) * np.cos(pq)],
                                   [rq * np.sin(tq) * np.sin(pq)],
                                   [rq * np.cos(tq)]])
                errors[convention] = abs(interp(coords)[0, 0] - np.sin(tq) * np.cos(pq))
                interp.unload()
            finally:
                fh.free_shared_memory()

        assert errors["theta_cell"] < 1e-4
        assert errors["theta_cell"] < 0.01 * errors["mu_node"]


@pytest.mark.skipif(
    not os.path.isdir(ATHENAK_SAMPLE_DIR),
    reason=f"no AthenaK sample data at {ATHENAK_SAMPLE_DIR}",
)
class TestRealFiles:
    """
    Asserts what must hold for *any* AthenaK dump rather than the geometry
    of whichever grid is on disk.  That has already changed once (linear
    radius with an equal-solid-angle polar axis, then geometric radius
    with a cell-centred uniform-theta one), and absorbing exactly that
    without being edited is the point of the reader.
    """

    def _path(self):
        import glob
        return sorted(glob.glob(f"{ATHENAK_SAMPLE_DIR}/*mhd_w_d*.vtk"))[0]

    def test_reads_a_real_dump(self):
        info = scan_vtk(self._path())
        n_r, n_th, n_ph = info["dims"]
        assert n_r > 1 and n_th > 1 and n_ph > 1
        assert info["n_points"] == n_r * n_th * n_ph
        assert info["time"] is not None
        assert FIELD_MAP["rho"] in info["scalars"]

    def test_grid_is_separable_and_supported(self):
        path = self._path()
        info = scan_vtk(path)
        _, _, n_ph = info["dims"]
        # read_grid raises unless POINTS is a separable (r, theta, phi) grid
        r, th, ph = read_grid(path, info)

        assert np.all(np.diff(r) > 0), "radius must be ascending"
        np.testing.assert_allclose(np.diff(ph), 2 * np.pi / n_ph, atol=1e-4)

        # polar_axis must recognise the convention, and the exactly uniform
        # nodes it returns must reproduce the file's own coordinates.
        name, nodes, flip, _ = polar_axis(th)
        assert name in ("theta", "mu")
        from_file = np.cos(th) if name == "mu" else th
        np.testing.assert_allclose(nodes, from_file[::-1] if flip else from_file, atol=1e-5)

    def test_every_field_is_present_at_every_time(self):
        """
        One variable per file makes it easy to end up with a variable
        dumped at a different cadence than the rest, which the pipeline
        rejects.  Fail here, with a readable message, instead of at the
        start of a production run.
        """
        import glob
        from collections import defaultdict
        per_time = defaultdict(set)
        for path in sorted(glob.glob(f"{ATHENAK_SAMPLE_DIR}/*.vtk")):
            info = scan_vtk(path)
            per_time[info["time"]] |= set(info["scalars"]) - {"weights"}
        assert per_time, "no AthenaK dumps found"
        everything = set().union(*per_time.values())
        gaps = {t: sorted(everything - have) for t, have in per_time.items()
                if have != everything}
        assert not gaps, f"fields missing at some times: {gaps}"


class TestUnusableSamples:
    """
    AthenaK's mean neutrino energies are J/n, so wherever the number
    density vanishes they carry no information -- arriving either as inf,
    or as a finite number up to the float32 ceiling depending on how far
    the denominator underflowed.  Both have to go, and substituting is
    right rather than masking, because the flux they multiply downstream is
    vanishing there anyway.
    """

    def _dataset(self, tmp_path, junk):
        r, th, ph = athenak_grid(12, 10, 16)
        field = sample_field(r, th, ph)
        broken = field.copy() * 15.0
        broken[5, 4, ::3] = junk
        for i_t, time in enumerate([0.0, 10.0]):
            write_athenak_vtk(str(tmp_path / f"a.{i_t}.vtk"), r, th, ph, time,
                              {"dens": field, "e:0": broken})
        return r, th, ph, field, broken

    def _load(self, tmp_path):
        fh = AthenaKFileHandler(
            interpolator=PchipInterpolator3D, directory=str(tmp_path),
            keys=["rho", "eps_nue"], n_cpu=1, files_per_step=2,
            interpolator_kwargs={"max_cache_size_GB": 0.05},
            rad_transform=None,  # synthetic fixture uses a linear r grid
        )
        fh.load_chunk(0, forward=True)
        return fh

    @pytest.mark.parametrize(
        "junk", [np.inf, -np.inf, np.nan, 3.4e38, -3.4e38, 5e4],
        ids=["inf", "-inf", "nan", "float32_max", "-float32_max", "merely_absurd"],
    )
    def test_unusable_samples_are_replaced(self, tmp_path, capsys, junk):
        """
        A finite but absurd value is just as unusable as an inf, and is the
        case a plain isfinite() check misses.
        """
        from src.athenak import FIELD_MAX_ABS, SANE_FILL, _warned_nonfinite
        _warned_nonfinite.clear()
        r, th, ph, field, broken = self._dataset(tmp_path, junk)

        fh = self._load(tmp_path)
        try:
            assert "replaced" in capsys.readouterr().out
            ng = PchipInterpolator3D.n_ghosts
            from multiprocessing.shared_memory import SharedMemory
            shm = SharedMemory(name=fh.shared_memory[0]["eps_nue"])
            try:
                buf = np.ndarray(fh.extra_data["shape"], dtype=np.float64,
                                 buffer=shm.buf).copy()
            finally:
                shm.close()
        finally:
            fh.free_shared_memory()

        interior = buf[:, ng:-ng, ng:-ng]
        bad = ~np.isfinite(broken) | (np.abs(broken) > FIELD_MAX_ABS["eps_nue"])
        assert bad.any(), "the test data should contain unusable samples"
        np.testing.assert_array_equal(interior[bad], SANE_FILL)
        np.testing.assert_allclose(interior[~bad], broken[~bad], rtol=1e-5)

    def test_plausible_values_are_left_alone(self, tmp_path):
        """The clamp must not touch data inside the physical range."""
        from src.athenak import _warned_nonfinite
        _warned_nonfinite.clear()
        r, th, ph, field, broken = self._dataset(tmp_path, 12.5)
        fh = self._load(tmp_path)
        try:
            ng = PchipInterpolator3D.n_ghosts
            from multiprocessing.shared_memory import SharedMemory
            shm = SharedMemory(name=fh.shared_memory[0]["eps_nue"])
            try:
                buf = np.ndarray(fh.extra_data["shape"], dtype=np.float64,
                                 buffer=shm.buf).copy()
            finally:
                shm.close()
        finally:
            fh.free_shared_memory()
        np.testing.assert_allclose(buf[:, ng:-ng, ng:-ng], broken, rtol=1e-5)

    def test_a_field_without_a_bound_keeps_large_values(self, tmp_path):
        """
        Only keys listed in FIELD_MAX_ABS are range-checked; a large density
        is a physical statement, not a broken sample.
        """
        from src.athenak import FIELD_MAX_ABS
        assert "rho" not in FIELD_MAX_ABS
        r, th, ph = athenak_grid(12, 10, 16)
        field = sample_field(r, th, ph)
        field[3, 3, 3] = 1e6
        for i_t, time in enumerate([0.0, 10.0]):
            write_athenak_vtk(str(tmp_path / f"a.{i_t}.vtk"), r, th, ph, time,
                              {"dens": field})
        fh = AthenaKFileHandler(
            interpolator=PchipInterpolator3D, directory=str(tmp_path),
            keys=["rho"], n_cpu=1, files_per_step=2,
            interpolator_kwargs={"max_cache_size_GB": 0.05},
            rad_transform=None,  # synthetic fixture uses a linear r grid
        )
        try:
            fh.load_chunk(0, forward=True)
            ng = PchipInterpolator3D.n_ghosts
            from multiprocessing.shared_memory import SharedMemory
            shm = SharedMemory(name=fh.shared_memory[0]["rho"])
            try:
                buf = np.ndarray(fh.extra_data["shape"], dtype=np.float64,
                                 buffer=shm.buf).copy()
            finally:
                shm.close()
        finally:
            fh.free_shared_memory()
        assert buf[3, ng + 3, ng + 3] == pytest.approx(1e6, rel=1e-5)


class TestRadTransformDefault:
    @staticmethod
    def _handler(tmp_path, **kwargs):
        return AthenaKFileHandler(
            interpolator=PchipInterpolator3D, directory=str(tmp_path),
            keys=["rho"], n_cpu=1, files_per_step=2,
            interpolator_kwargs={"max_cache_size_GB": 0.05}, **kwargs,
        )

    def test_header_without_spacing_is_log(self, tmp_path):
        make_dataset(tmp_path, times=[0.0, 10.0], spacing="log", header="")
        fh = self._handler(tmp_path)
        try:
            assert fh.extra_data["rad_transform"] == "log"
        finally:
            fh.free_shared_memory()

    @pytest.mark.parametrize("spacing, r_scale, want", [
        ("log", None, "log"),
        ("linear", None, None),
        ("sinh", 20.0, ("asinh", 20.0)),
    ])
    def test_header_decides(self, tmp_path, spacing, r_scale, want):
        make_dataset(tmp_path, times=[0.0, 10.0], spacing=spacing, r_scale=r_scale)
        fh = self._handler(tmp_path)
        try:
            assert fh.extra_data["rad_transform"] == want
            assert fh.extra_data["r_spacing"] == spacing
        finally:
            fh.free_shared_memory()

    def test_explicit_transform_wins(self, tmp_path):
        make_dataset(tmp_path, times=[0.0, 10.0], spacing="sinh", r_scale=20.0)
        fh = self._handler(tmp_path, rad_transform=("asinh", 5.0))
        try:
            assert fh.extra_data["rad_transform"] == ("asinh", 5.0)
        finally:
            fh.free_shared_memory()

    def test_header_inconsistent_with_radii_is_refused(self, tmp_path):
        make_dataset(tmp_path, times=[0.0, 10.0], spacing="linear",
                     header=" r_spacing=sinh r_scale=20.0")
        with pytest.raises(ValueError, match="not uniformly spaced"):
            self._handler(tmp_path)

    def test_sinh_without_scale_is_refused(self, tmp_path):
        make_dataset(tmp_path, times=[0.0, 10.0], spacing="sinh", r_scale=20.0,
                     header=" r_spacing=sinh")
        with pytest.raises(ValueError, match="r_scale"):
            self._handler(tmp_path)

    def test_scan_vtk_reads_tokens(self, tmp_path):
        r, th, ph = athenak_grid(spacing="sinh", r_scale=20.0)
        path = str(tmp_path / "a.vtk")
        write_athenak_vtk(path, r, th, ph, 1.0, {"dens": sample_field(r, th, ph)},
                          header=" xc=0 r_spacing=sinh r_scale=20.000000000000001")
        info = scan_vtk(path)
        assert info["r_spacing"] == "sinh"
        assert info["r_scale"] == pytest.approx(20.0)

    def test_resolve(self):
        assert resolve_rad_transform("auto", None, None) == "log"
        assert resolve_rad_transform("none", "sinh", 3.0) is None
        assert resolve_rad_transform("log", "sinh", 3.0) == "log"
        assert header_rad_transform("sinh", 3.0) == ("asinh", 3.0)
        with pytest.raises(ValueError, match="Unknown r_spacing"):
            header_rad_transform("cubic", None)


class TestSinhGrid:
    """Native cells and interpolation on an AthenaK r_spacing = sinh grid."""

    R_SCALE = 20.0

    def _loaded(self, tmp_path, with_velocity=False, n_r=16, r_min=2.0, r_max=400.0):
        raw = ("dens",) + (("win_Vx", "win_Vy", "win_Vz") if with_velocity else ())
        keys = ["rho"] + (list(TestNativeCellWeights.VEL) if with_velocity else [])
        make_dataset(tmp_path, times=[0.0, 10.0], keys=raw, convention="theta_cell",
                     n_r=n_r, r_min=r_min, r_max=r_max, spacing="sinh",
                     r_scale=self.R_SCALE)
        extra = {"vel_keys": TestNativeCellWeights.VEL} if with_velocity else {}
        fh = TestFileHandler._handler(None, tmp_path, keys, **extra)
        fh.load_chunk(0, forward=True)
        return fh

    def test_radial_edges_are_asinh_midpoints(self, tmp_path):
        fh = self._loaded(tmp_path)
        try:
            r = np.asarray(fh.extra_data["r"], dtype=float)
            lo, hi, _ = fh.native_cell_weights(0)
            r_lo, r_hi = np.unique(lo[0]), np.unique(hi[0])
            x = np.arcsinh(r / self.R_SCALE)
            np.testing.assert_allclose(np.arcsinh(r_hi[:-1] / self.R_SCALE),
                                       (x[:-1] + x[1:]) / 2, rtol=1e-12)
            np.testing.assert_allclose(r_lo[1:], r_hi[:-1], rtol=1e-12)
            assert np.all((r_lo <= r) & (r < r_hi))
        finally:
            fh.free_shared_memory()

    def test_lower_edge_is_clipped_at_the_origin(self, tmp_path):
        r = radial_grid(8, 0.1, 40.0, "sinh", self.R_SCALE)
        assert node_edges(r, ("asinh", self.R_SCALE))[0] < 0
        fh = self._loaded(tmp_path, n_r=8, r_min=0.1, r_max=40.0)
        try:
            lo, hi, w = fh.native_cell_weights(0)
            assert lo[0].min() == 0.0
            assert np.all(w >= 0)
        finally:
            fh.free_shared_memory()

    def test_surface_takes_the_shell_whose_cell_contains_the_radius(self, tmp_path):
        fh = self._loaded(tmp_path, with_velocity=True)
        try:
            r = np.asarray(fh.extra_data["r"])
            x = np.arcsinh(r / self.R_SCALE)
            # just inside shell 4's cell, below the ln-r midpoint it would use
            target = float(self.R_SCALE * np.sinh((x[3] + x[4]) / 2) * 1.001)
            assert TestNativeCellWeights._containing_shell(fh, target) == 4
            _, _, w = fh.native_cell_weights(0, surface_radius=target)
            _, _, w_node = fh.native_cell_weights(0, surface_radius=float(r[4]))
            np.testing.assert_allclose(w, w_node, rtol=1e-12)
        finally:
            fh.free_shared_memory()

    def test_interpolator_reproduces_the_nodes(self, tmp_path):
        fh = self._loaded(tmp_path)
        try:
            got, _ = TestNativeCellWeights._at_nodes(fh, ("rho",))
            want = fh.native_cell_values(0, ("rho",))
            got, want = TestNativeCellWeights._comparable(fh, got.ravel(), want.ravel())
            np.testing.assert_allclose(got, want, rtol=1e-6)
        finally:
            fh.free_shared_memory()


class TestBuildKeySpecs:
    """Unit tests for the heavy_neutrinos species-combination logic."""

    def test_light_species_always_direct(self):
        specs = _build_key_specs(["eps_nue", "F_anue"], "sum")
        assert specs["eps_nue"] == ("direct", "e:0")
        assert specs["F_anue"] == ("direct", "|F|:1")

    def test_non_species_keys_use_field_map(self):
        specs = _build_key_specs(["rho", "T", "raw_pass_through"], "sum")
        assert specs["rho"] == ("direct", "dens")
        assert specs["T"] == ("direct", "temperature")
        # not in FIELD_MAP -> passes through unchanged
        assert specs["raw_pass_through"] == ("direct", "raw_pass_through")

    def test_sum_combines_heavy_species(self):
        specs = _build_key_specs(["eps_nux", "eps_anux", "F_nux", "F_anux"], "sum")
        assert specs["F_nux"] == ("sum", "|F|:2", "|F|:3")
        assert specs["eps_nux"] == ("weighted_avg", "e:2", "e:3", "|F|:2", "|F|:3")
        assert "eps_anux" not in specs
        assert "F_anux" not in specs

    def test_drop_omits_heavy_species(self):
        specs = _build_key_specs(["rho", "eps_nux", "eps_anux", "F_nux", "F_anux"], "drop")
        assert set(specs) == {"rho"}

    def test_separate_keeps_all_four(self):
        specs = _build_key_specs(["eps_nux", "eps_anux", "F_nux", "F_anux"], "separate")
        assert specs["eps_nux"] == ("direct", "e:2")
        assert specs["eps_anux"] == ("direct", "e:3")
        assert specs["F_nux"] == ("direct", "|F|:2")
        assert specs["F_anux"] == ("direct", "|F|:3")

    def test_rejects_unknown_mode(self):
        with pytest.raises(ValueError, match="heavy_neutrinos"):
            _build_key_specs(["rho"], "bogus")


class TestHeavyNeutrinos:
    """
    End-to-end checks that AthenaKFileHandler actually combines nux/anux
    the way TestBuildKeySpecs says it resolves them to.
    """

    def _write(self, tmp_path, e2, e3, f2, f3):
        r, th, ph = athenak_grid(6, 8, 8)
        shape = (len(r), len(th), len(ph))
        zeros = np.zeros(shape)
        for i_t, time in enumerate([0.0, 10.0]):
            write_athenak_vtk(
                str(tmp_path / f"a.rad_m1_e.{i_t:05d}.vtk"), r, th, ph, time,
                {"e:0": zeros, "e:1": zeros, "e:2": e2, "e:3": e3},
            )
            write_athenak_vtk(
                str(tmp_path / f"a.rad_m1_absF.{i_t:05d}.vtk"), r, th, ph, time,
                {"|F|:0": zeros, "|F|:1": zeros, "|F|:2": f2, "|F|:3": f3},
            )
        return r, th, ph

    def _load(self, tmp_path, keys, heavy_neutrinos):
        fh = AthenaKFileHandler(
            interpolator=PchipInterpolator3D, directory=str(tmp_path),
            keys=list(keys), n_cpu=1, files_per_step=2,
            interpolator_kwargs={"max_cache_size_GB": 0.05},
            rad_transform=None,  # synthetic fixture uses a linear r grid
            heavy_neutrinos=heavy_neutrinos,
        )
        fh.load_chunk(0, forward=True)
        return fh

    def _interior(self, fh, key):
        ng = PchipInterpolator3D.n_ghosts
        from multiprocessing.shared_memory import SharedMemory
        shm = SharedMemory(name=fh.shared_memory[0][key])
        try:
            buf = np.ndarray(fh.extra_data["shape"], dtype=np.float64, buffer=shm.buf).copy()
        finally:
            shm.close()
        return buf[:, ng:-ng, ng:-ng]

    def test_sum_combines_flux_and_weighted_average(self, tmp_path):
        r, th, ph = athenak_grid(6, 8, 8)
        shape = (len(r), len(th), len(ph))
        rng = np.random.default_rng(0)
        f2 = rng.uniform(1e-3, 1.0, shape)
        f3 = rng.uniform(1e-3, 1.0, shape)
        e2 = rng.uniform(5.0, 30.0, shape)
        e3 = rng.uniform(5.0, 30.0, shape)
        self._write(tmp_path, e2, e3, f2, f3)

        fh = self._load(tmp_path, ["F_nux", "eps_nux"], "sum")
        try:
            np.testing.assert_allclose(self._interior(fh, "F_nux"), f2 + f3, rtol=1e-5)
            expected_eps = (f2 * e2 + f3 * e3) / (f2 + f3)
            np.testing.assert_allclose(self._interior(fh, "eps_nux"), expected_eps, rtol=1e-5)
        finally:
            fh.free_shared_memory()

    def test_sum_zero_flux_gives_zero_not_nan(self, tmp_path):
        """A vacuum species' 0/0 average energy must not poison the average."""
        r, th, ph = athenak_grid(6, 8, 8)
        shape = (len(r), len(th), len(ph))
        zeros = np.zeros(shape)
        e2 = np.full(shape, np.nan)
        e3 = np.full(shape, np.inf)
        self._write(tmp_path, e2, e3, zeros, zeros)

        fh = self._load(tmp_path, ["eps_nux"], "sum")
        try:
            np.testing.assert_array_equal(self._interior(fh, "eps_nux"), 0.0)
        finally:
            fh.free_shared_memory()

    def test_drop_leaves_heavy_keys_unresolved(self, tmp_path):
        """
        With no spec at all for a dropped key, FileHandler.parse_files's
        own missing-key check must catch it (rather than silently leaving
        its shared-memory buffer uninitialised) -- as long as at least one
        *other* requested key does resolve, so parse_files gets far enough
        to compare "found somewhere" against "found at every time" instead
        of bailing out earlier with "no valid data at all".
        """
        r, th, ph = athenak_grid(6, 8, 8)
        shape = (len(r), len(th), len(ph))
        zeros = np.zeros(shape)
        self._write(tmp_path, zeros, zeros, zeros, zeros)
        for i_t, time in enumerate([0.0, 10.0]):
            write_athenak_vtk(str(tmp_path / f"a.mhd_w_d.{i_t:05d}.vtk"), r, th, ph, time,
                              {"dens": sample_field(r, th, ph)})
        with pytest.raises(KeyError, match="eps_nux"):
            self._load(tmp_path, ["rho", "eps_nux"], "drop")

    def test_separate_keeps_species_distinct(self, tmp_path):
        r, th, ph = athenak_grid(6, 8, 8)
        shape = (len(r), len(th), len(ph))
        e2 = np.full(shape, 12.3)
        e3 = np.full(shape, 18.7)
        zeros = np.zeros(shape)
        self._write(tmp_path, e2, e3, zeros, zeros)

        fh = self._load(tmp_path, ["eps_nux", "eps_anux"], "separate")
        try:
            np.testing.assert_allclose(self._interior(fh, "eps_nux"), e2)
            np.testing.assert_allclose(self._interior(fh, "eps_anux"), e3)
        finally:
            fh.free_shared_memory()

    def test_invalid_mode_rejected_at_construction(self, tmp_path):
        with pytest.raises(ValueError, match="heavy_neutrinos"):
            AthenaKFileHandler(
                interpolator=PchipInterpolator3D, directory=str(tmp_path),
                keys=["rho"], n_cpu=1, files_per_step=2,
                interpolator_kwargs={"max_cache_size_GB": 0.05},
                heavy_neutrinos="bogus",
            )


class TestNativeCellWeights:
    """
    The native weight grid for the mass-weighted seeding modes.

    Two things have to hold. The cells must *tile* the sphere: whatever
    convention the polar axis is in, and whether or not its samples sit on the
    poles, the measures have to sum to the full solid angle. And the weight
    handed back must be the cell's mass, built from the handler's own
    MassDensity rather than from a raw field the caller then reinterprets. If
    either is wrong, every sampled mass is off by the same factor and nothing
    downstream would notice.
    """

    VEL = ("V_u_x", "V_u_y", "V_u_z")

    @staticmethod
    def _loaded(tmp_path, convention, with_velocity=False):
        raw = ("dens",) + (("win_Vx", "win_Vy", "win_Vz") if with_velocity else ())
        keys = ["rho"] + (list(TestNativeCellWeights.VEL) if with_velocity else [])
        make_dataset(tmp_path, times=[0.0, 10.0], keys=raw, convention=convention)
        extra = {"vel_keys": TestNativeCellWeights.VEL} if with_velocity else {}
        fh = TestFileHandler._handler(None, tmp_path, keys, **extra)
        fh.load_chunk(0, forward=True)
        return fh

    @staticmethod
    def _at_nodes(fh, keys, i_r=None):
        """The requested keys at every grid node, via the interpolator."""
        ng = fh.n_ghosts
        r = np.asarray(fh.extra_data['r'], dtype=float)
        nodes = np.asarray(fh.extra_data['polar_nodes'], dtype=float)[ng:-ng]
        ph = np.asarray(fh.extra_data['ph'], dtype=float)[ng:-ng]
        th = (np.arccos(np.clip(nodes, -1.0, 1.0))
              if fh.extra_data['polar'] == 'mu' else nodes)
        r_sel = r if i_r is None else r[i_r:i_r + 1]
        rg, tg, pg = np.meshgrid(r_sel, th, ph, indexing='ij')
        pos = np.array([(rg * np.sin(tg) * np.cos(pg)).ravel(),
                        (rg * np.sin(tg) * np.sin(pg)).ravel(),
                        (rg * np.cos(tg)).ravel()])
        interp = type(fh).setup_interpolator(
            {k: fh.shared_memory[0][k] for k in keys}, fh.extra_data)
        interp.load()
        try:
            return interp(pos), pos
        finally:
            interp.unload()

    @pytest.mark.parametrize("convention", ["mu_node", "theta_cell"])
    def test_cells_tile_the_full_solid_angle(self, tmp_path, convention):
        fh = self._loaded(tmp_path, convention)
        try:
            lo, hi, w = fh.native_cell_weights(0)
            assert lo.shape == hi.shape == (3, w.size)
            assert np.all(hi >= lo)
            r = np.asarray(fh.extra_data['r'])
            n_ang = w.size // len(r)
            # one radial shell's worth of cells covers the whole sphere
            solid = ((hi[1] - lo[1]) * (hi[2] - lo[2]))[:n_ang].sum()
            assert solid == pytest.approx(4 * np.pi, rel=1e-12)
        finally:
            fh.free_shared_memory()

    @pytest.mark.parametrize("convention", ["mu_node", "theta_cell"])
    def test_cos_theta_bounds_reach_both_poles(self, tmp_path, convention):
        """
        Clipping to [-1, 1] is what makes a node-centred axis work: its first
        and last samples sit *on* the poles and so own only half a cell.
        """
        fh = self._loaded(tmp_path, convention)
        try:
            lo, hi, _ = fh.native_cell_weights(0)
            assert lo[1].min() == pytest.approx(-1.0)
            assert hi[1].max() == pytest.approx(1.0)
        finally:
            fh.free_shared_memory()

    @staticmethod
    def _containing_shell(fh, radius):
        """Index of the shell whose cell holds `radius`."""
        edges = node_edges(np.asarray(fh.extra_data['r'], dtype=float),
                           fh.extra_data['rad_transform'])
        return int(np.searchsorted(edges, radius, 'right')) - 1

    def test_surface_takes_the_shell_whose_cell_contains_the_radius(self, tmp_path):
        """
        Off a node, the sphere stays where it was asked for and the flux comes
        from the shell whose cell it passes through -- measured at that shell's
        own radius, so it equals the flux requested exactly on the node.
        """
        fh = self._loaded(tmp_path, "mu_node", with_velocity=True)
        try:
            r = np.asarray(fh.extra_data['r'])
            target = float(r[3]) * 1.01          # deliberately off-grid
            j = self._containing_shell(fh, target)
            lo, hi, w = fh.native_cell_weights(0, surface_radius=target)
            _, _, w_node = fh.native_cell_weights(0, surface_radius=float(r[j]))
            assert lo.shape == hi.shape == (2, w.size)   # (cos theta, phi)
            np.testing.assert_allclose(w, w_node, rtol=1e-12)
            solid = ((hi[0] - lo[0]) * (hi[1] - lo[1])).sum()
            assert solid == pytest.approx(4 * np.pi, rel=1e-12)
        finally:
            fh.free_shared_memory()

    def test_a_radius_beyond_the_shells_is_refused(self, tmp_path):
        fh = self._loaded(tmp_path, "mu_node", with_velocity=True)
        try:
            r = np.asarray(fh.extra_data['r'])
            with pytest.raises(ValueError, match="outside the dumped shells"):
                fh.native_cell_weights(0, surface_radius=float(r[-1]) * 2)
        finally:
            fh.free_shared_memory()

    @staticmethod
    def _comparable(fh, got, want):
        """
        The two arrays restricted to where they can be compared at all.

        Two carve-outs, neither of them about the hook. On a node-centred polar
        axis every phi at the pole is the same Cartesian point, so the
        interpolator cannot reproduce a phi-dependent sample there however
        right the handler is. And the interpolator returns NaN where a query
        falls outside its support. Everywhere else the two must agree exactly.
        """
        ng = fh.n_ghosts
        n_th = len(np.asarray(fh.extra_data['polar_nodes'])) - 2 * ng
        n_ph = len(np.asarray(fh.extra_data['ph'])) - 2 * ng
        cut = (slice(None), slice(1, -1), slice(None))
        got = got.reshape(-1, n_th, n_ph)[cut].ravel()
        want = want.reshape(-1, n_th, n_ph)[cut].ravel()
        ok = np.isfinite(want) & np.isfinite(got)
        assert ok.sum() > 0.5 * ok.size, "too little left to compare"
        return got[ok], want[ok]

    @pytest.mark.parametrize("convention", ["mu_node", "theta_cell"])
    def test_weight_is_the_cell_mass(self, tmp_path, convention):
        """
        The point of going native is skipping the interpolator, so the weight
        must equal density-at-the-node times cell volume -- PCHIP reproduces
        its own nodes, so the two routes have to agree exactly.
        """
        fh = self._loaded(tmp_path, convention)
        try:
            lo, hi, w = fh.native_cell_weights(0)
            rho, _ = self._at_nodes(fh, ("rho",))
            dV = (hi[0]**3 - lo[0]**3) / 3 * (hi[1] - lo[1]) * (hi[2] - lo[2])
            np.testing.assert_allclose(*self._comparable(fh, w, rho[0] * dV),
                                       rtol=1e-6)
        finally:
            fh.free_shared_memory()

    def test_an_adm_mass_switches_the_weight_to_the_conserved_density(self, tmp_path):
        """
        With an ADM mass the handler weights on D = rho*W*sqrt(gamma) instead
        of rho, and nothing outside it is told: the seeders call the same hook
        either way. The ratio of the two weights must be exactly the
        densitization factor at each cell.
        """
        make_dataset(tmp_path, times=[0.0, 10.0], keys=("dens", "u_t"),
                     convention="mu_node")
        plain = TestFileHandler._handler(None, tmp_path, ["rho", "u_t"])
        dens = TestFileHandler._handler(None, tmp_path, ["rho", "u_t"],
                                        adm_mass=2.7)
        try:
            plain.load_chunk(0, forward=True)
            dens.load_chunk(0, forward=True)
            lo, hi, w_plain = plain.native_cell_weights(0)
            _, _, w_dens = dens.native_cell_weights(0)
            u_t, _ = self._at_nodes(plain, ("u_t",))
            want = w_plain * densitization_factor(
                (lo[0] + hi[0]) / 2, u_t[0], 2.7)
            np.testing.assert_allclose(*self._comparable(plain, w_dens, want),
                                       rtol=1e-6)
        finally:
            plain.free_shared_memory()
            dens.free_shared_memory()

    def test_surface_weight_is_the_radial_mass_flux(self, tmp_path):
        """
        A surface cell's weight is mass per unit time, so it carries the sign
        of v_r. Checked against the interpolator at the shell's own nodes.
        """
        fh = self._loaded(tmp_path, "mu_node", with_velocity=True)
        try:
            r = np.asarray(fh.extra_data['r'])
            i_r = 3
            lo, hi, w = fh.native_cell_weights(
                0, surface_radius=float(r[i_r]))
            vals, pos = self._at_nodes(fh, ("rho", *self.VEL), i_r=i_r)
            v_r = sum(pos[i] * vals[1 + i] for i in range(3)) \
                / np.linalg.norm(pos, axis=0)
            dA = float(r[i_r])**2 * (hi[0] - lo[0]) * (hi[1] - lo[1])
            np.testing.assert_allclose(
                *self._comparable(fh, w, vals[0] * v_r * dA), rtol=1e-6)
            assert np.any(w < 0) and np.any(w > 0)
        finally:
            fh.free_shared_memory()
