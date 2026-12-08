# SPDX-FileCopyrightText: 2026 HUANG Qiu-yu
# SPDX-License-Identifier: GPL-3.0-or-later

"""Offline CALC11 helpers for delay and UVW coefficients."""

import numpy as np
from astropy import coordinates as ac
from astropy.time import Time


def _create_calc(**options):
    from pycalc11 import Calc

    return Calc(**options)


def func0(mjd, name, x, y, z, ra, dec):
    start_time = Time(mjd, format="mjd", scale="utc")
    duration_min = 0
    site_locs = [ac.EarthLocation(x, y, z, "m")]
    site_names = [name]  # CALC11 ocean-loading station names.
    source_coords = ac.SkyCoord([ra], [dec], unit="deg", frame="icrs")
    interval = 1
    ci = _create_calc(
        station_names=site_names,
        station_coords=site_locs,
        source_coords=source_coords,
        start_time=start_time,
        duration_min=duration_min,
        d_interval=interval,
        base_mode="geocenter",
        uvw_mode="exact",
        dry_atm=True,
        wet_atm=True,
    )
    ci.run_driver()

    x = np.arange(0, 240, interval)
    y = np.squeeze(np.squeeze(ci.delay))
    dm = np.flip(np.polyfit(x, y, 5))
    y = np.squeeze(np.squeeze(ci.delay_rate))
    drm = np.flip(np.polyfit(x, y, 5))
    return (
        dm[0], dm[1], dm[2], dm[3], dm[4], dm[5],
        drm[0], drm[1], drm[2], drm[3], drm[4], drm[5],
    )


def func1(mjd, name0, x0, y0, z0, name1, x1, y1, z1, ra, dec):
    start_time = Time(mjd, format="mjd", scale="utc")
    duration_min = 0
    site_locs = [
        ac.EarthLocation(x0, y0, z0, "m"),
        ac.EarthLocation(x1, y1, z1, "m"),
    ]
    site_names = [name0, name1]
    source_coords = ac.SkyCoord([ra], [dec], unit="deg", frame="icrs")
    interval = 1
    ci = _create_calc(
        station_names=site_names,
        station_coords=site_locs,
        source_coords=source_coords,
        start_time=start_time,
        duration_min=duration_min,
        d_interval=interval,
        base_mode="baseline",
        uvw_mode="exact",
        dry_atm=True,
        wet_atm=True,
    )
    ci.run_driver()

    x = np.arange(0, 240, interval)
    y = ci.uvw.reshape(int(2 * 240 / interval), 3)[1::2, 0:1]
    um = np.flip(np.polyfit(x, y, 5))
    y = ci.uvw.reshape(int(2 * 240 / interval), 3)[1::2, 1:2]
    vm = np.flip(np.polyfit(x, y, 5))
    y = ci.uvw.reshape(int(2 * 240 / interval), 3)[1::2, 2:3]
    wm = np.flip(np.polyfit(x, y, 5))
    return (
        um[0], um[1], um[2], um[3], um[4], um[5],
        vm[0], vm[1], vm[2], vm[3], vm[4], vm[5],
        wm[0], wm[1], wm[2], wm[3], wm[4], wm[5],
    )


def func2(mjd, name, x, y, z, ra, dec):
    start_time = Time(mjd, format="mjd", scale="utc")
    duration_min = 0
    site_locs = [ac.EarthLocation(x, y, z, "m")]
    site_names = [name]
    source_coords = ac.SkyCoord([ra], [dec], unit="deg", frame="icrs")
    interval = 1
    ci = _create_calc(
        station_names=site_names,
        station_coords=site_locs,
        source_coords=source_coords,
        start_time=start_time,
        duration_min=duration_min,
        d_interval=interval,
        base_mode="geocenter",
        uvw_mode="exact",
        dry_atm=True,
        wet_atm=True,
    )
    ci.run_driver()

    x = np.arange(0, 240, interval)
    y = ci.uvw.reshape(int(240 / interval), 3)[0::1, 0:1]
    um = np.flip(np.polyfit(x, y, 5))
    y = ci.uvw.reshape(int(240 / interval), 3)[0::1, 1:2]
    vm = np.flip(np.polyfit(x, y, 5))
    y = ci.uvw.reshape(int(240 / interval), 3)[0::1, 2:3]
    wm = np.flip(np.polyfit(x, y, 5))
    return (
        um[0], um[1], um[2], um[3], um[4], um[5],
        vm[0], vm[1], vm[2], vm[3], vm[4], vm[5],
        wm[0], wm[1], wm[2], wm[3], wm[4], wm[5],
    )
