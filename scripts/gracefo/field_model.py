"""계수 역산에서 사용한 지구 고정 위치, 관성 변환과 자기장 보간."""
import hashlib
from pathlib import Path

import numpy as np
from scipy.interpolate import CubicSpline


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class FieldModel:
    def __init__(self, directory, cfg):
        import chaosmagpy as cp
        from astropy.time import Time
        from astropy.utils import iers

        self.cfg = cfg
        chaos = directory / "CHAOS-7.18.mat"
        rc = directory / "RC_1997-2024_June24_v5.dat"
        eop = directory / "eopc04.1962-now"
        self.hashes = {p.name: sha256(p) for p in (chaos, rc, eop)}
        self.spectra = {key: sha256(Path(cp.basicConfig[key]))
                        for key in ("file.SM_spectrum", "file.GSM_spectrum")}
        iers.conf.auto_download = False
        iers.conf.iers_degraded_accuracy = "error"
        self.table = iers.IERS_B.open(str(eop.resolve()))
        iers.earth_orientation_table.set(self.table)
        self.epoch = Time(cfg["gps_epoch_tai"], scale="tai")
        self.model = cp.load_CHAOS_matfile(str(chaos))
        table = cp.data_utils.load_RC_datfile(str(rc))
        self.rc_time, self.rc_e, self.rc_i = table[["time", "RC_e", "RC_i"]].to_numpy().T
        if (cfg["model_chunk_size"] <= 0 or np.any(np.diff(self.rc_time) <= 0)
                or not np.isfinite([self.rc_time, self.rc_e, self.rc_i]).all()
                or not 0 < cfg["core_nmax"] <= self.model.model_tdep.nmax
                or not 0 < cfg["static_nmax"] <= self.model.model_static.nmax):
            raise ValueError("자기장 차수, 계산 묶음 크기 또는 RC 자료가 올바르지 않습니다")

    def geometry(self, gps):
        import erfa
        from astropy import units as u
        from astropy.time import TimeDelta

        instant = self.epoch + TimeDelta(np.asarray(gps), format="sec")
        xp, yp = self.table.pm_xy(instant)
        tt, ut1 = instant.tt, instant.ut1
        rot = erfa.c2t06a(tt.jd1, tt.jd2, ut1.jd1, ut1.jd2,
                          xp.to_value(u.rad), yp.to_value(u.rad))
        return instant.utc.mjd - self.cfg["mjd2000_origin"], rot.swapaxes(-1, -2)

    def exact(self, mjd, positions, rotation):
        if np.any(mjd < self.rc_time[0]) or np.any(mjd > self.rc_time[-1]):
            raise ValueError("자기장 시각이 RC 자료의 범위를 벗어났습니다")
        result = np.empty_like(positions, dtype=float)
        size = self.cfg["model_chunk_size"]
        for start in range(0, len(mjd), size):
            sl = slice(start, start + size)
            t = mjd[sl]
            xyz = positions[sl] / 1000.0
            radius = np.linalg.norm(xyz, axis=1)
            theta = np.arccos(np.clip(xyz[:, 2] / radius, -1.0, 1.0))
            phi = np.arctan2(xyz[:, 1], xyz[:, 0])
            args = (t, radius, np.degrees(theta), np.degrees(phi))
            internal = np.array(self.model.synth_values_tdep(*args, nmax=self.cfg["core_nmax"]))
            internal += self.model.synth_values_static(*args[1:], nmax=self.cfg["static_nmax"])
            external = np.array(self.model.synth_values_gsm(*args, source="all"))
            external += self.model.synth_values_sm(*args, rc_e=np.interp(t, self.rc_time, self.rc_e),
                                                    rc_i=np.interp(t, self.rc_time, self.rc_i), source="all")
            st, ct, sp, cp = np.sin(theta), np.cos(theta), np.sin(phi), np.cos(phi)
            basis = np.stack([np.column_stack((st*cp, st*sp, ct)),
                              np.column_stack((ct*cp, ct*sp, -st)),
                              np.column_stack((-sp, cp, np.zeros_like(phi)))], axis=2)
            result[sl] = np.einsum("nij,jn->ni", rotation[sl] @ basis, internal + external) / 1000.0
        if not np.isfinite(result).all():
            raise ValueError("자기장 계산에 유한하지 않은 값이 있습니다")
        return result

    def interpolate(self, grid, positions, mag_t, gni_grid=None, gni_pos=None):
        mjd, rot = self.geometry(grid)
        if gni_grid is not None:
            i = gni_grid - grid[0]
            pred = np.einsum("nij,nj->ni", rot[i], positions[i])
            error = np.linalg.norm(pred - gni_pos, axis=1)
            angle = np.arctan2(np.linalg.norm(np.cross(pred, gni_pos), axis=1),
                               np.einsum("ij,ij->i", pred, gni_pos))
            if (np.any(error >= self.cfg["frame_max_position_m"])
                    or np.any(angle >= self.cfg["frame_max_direction_rad"])):
                raise ValueError("GNV와 GNI 위치의 좌표 변환 오차가 조사 한계를 넘습니다")
        values = self.exact(mjd, positions, rot)
        return CubicSpline(grid, values, axis=0, extrapolate=False)(mag_t)


class FieldValidation:
    """중복 없는 무작위 우선순위 표집. 선택한 위치와 보간값만 보관한다."""

    def __init__(self, cfg, satellite):
        self.limit = cfg["validation_count"]
        self.rng = np.random.default_rng([cfg["validation_seed"], ord(satellite)])
        self.priority = np.empty(0)
        self.rows = np.empty((0, 7))
        self.count = 0

    def add(self, times, grid, position, interpolated):
        self.count += len(times)
        priority = np.r_[self.priority, self.rng.random(len(times))]
        pos = np.column_stack([np.interp(times, grid, component) for component in position.T])
        rows = np.concatenate([self.rows, np.column_stack((times, pos, interpolated))])
        keep = np.argpartition(priority, self.limit - 1)[:self.limit] if len(rows) > self.limit else slice(None)
        self.priority, self.rows = priority[keep], rows[keep]

    def compare(self, model):
        times = self.rows[:, 0]
        mjd, rot = model.geometry(times)
        direct = model.exact(mjd, self.rows[:, 1:4], rot)
        delta = (self.rows[:, 4:] - direct) * 1000.0
        norm = np.linalg.norm(delta, axis=1)
        worst = np.argmax(norm)
        return dict(count=len(norm), eligible_count=self.count, max_norm_nT=float(norm[worst]),
                    worst_time_gps_s=float(times[worst]), max_abs_axis_nT=np.abs(delta).max(axis=0).tolist(),
                    rms_norm_nT=float(np.sqrt(np.mean(norm**2))))
