#!/usr/bin/env python3
"""Precompute direct-to-Earth visibility from the LOLA rasters shipped with SmallStep.

The maps are the fraction of time the centre of the Earth is above the LOLA
terrain horizon, and the clearance of that centre at the mean sub-Earth
direction of the same samples.

Assumptions (also written into data/earthvis.json):
  * Elevations are the app's displacement PNGs: tex/hi/polar_disp.png inside
    the 80°S stereographic cap (the resampled LOLA 80 m product) and
    tex/hi/moon_disp.png elsewhere (LOLA 16 px/deg product in the CGI Moon Kit).
    Both use the app's linear map dispLo..dispHi.
  * Earth's direction and distance are the app's Meeus ephemeris (ephem() in
    index.html), sampled every 2 days across one 18.6-year nodal cycle.
  * A point is visible when the elevation of the Earth's centre exceeds the
    maximum elevation angle of the terrain along that azimuth, out to 200 km.
    The Earth's disk (partial visibility) is not counted.
  * No atmosphere and no refraction.
  * Horizon azimuth bins are 4°. The polar product is computed at 512×512 and
    nearest-neighbour upscaled to the 1024×1024 hi texture. The global product
    is computed at 1024×512 (the lo globe grid) and nearest-upscaled to
    2048×1024.

Encoding (same as the app's mode-0 data layers): 0 = no data, 1..255 = value.
  fraction: (raw-1)/254 = fraction of samples
  margin:   (raw-1)/254 maps -15° .. +15° of clearance (saturated outside)
"""
from __future__ import annotations

import json
import math
import os
from datetime import datetime, timedelta, timezone

import numpy as np
from numba import njit, prange
from PIL import Image

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
R = 1737.4  # km, same radius as the app
DISP_LO = -8518.19921875  # m
DISP_HI = 10416.568359375
RMAX = 2 * R * math.tan(math.radians(5.0))  # stereographic radius of the 80°S cap
NAZ = 90
STEP_KM = 1.5
MAX_KM = 200.0
MARGIN_LIM = 15.0  # degrees, colour-scale saturation
T0 = datetime(2007, 9, 15, tzinfo=timezone.utc)  # ~one nodal period before 2026-04
STEP_DAYS = 2
N_SAMP = 3398  # 3398*2 d = 6796 d ≈ 18.61 yr

SITES = {
    "sp": (-90.0, 0.0),
    "shack": (-89.67, 129.78),
    "ridge": (-89.684, -163.261),
    "malap": (-85.99, -2.93),
    "a3cab": (-83.552, -68.416),
    "a3haw": (-86.635, -23.672),
    "a3mal": (-85.925, -1.205),
    "a3mmp": (-84.291, 27.427),
    "a3mm": (-85.409, 30.837),
    "a3nr1": (-85.423, 36.190),
    "a3nr2": (-83.976, 57.961),
    "a3dg2": (-88.142, -63.662),
    "a3sla": (-87.256, 125.218),
    "ap11": (0.674, 23.473),
    "ap12": (-3.012, -23.422),
    "ap14": (-3.645, -17.471),
    "ap15": (26.132, 3.634),
    "ap16": (-8.973, 15.500),
    "ap17": (20.191, 30.772),
    "imb": (32.8, -15.6),
    "tra": (8.5, 31.4),
    "ser": (28.0, 17.5),
    "fri": (56.0, 1.4),
    "pro": (18.4, -57.4),
    "cri": (17.0, 59.1),
    "nub": (-21.3, -16.6),
    "fec": (-7.8, 51.3),
}


def n360(x):
    return x % 360.0


def wrap180(x):
    x = n360(x)
    return x - 360.0 if x > 180.0 else x


def ephem_earth(date: datetime):
    """Port of index.html ephem(): sub-Earth lat/lon (deg) and distance (km)."""
    s = math.sin
    c = math.cos
    rad = math.radians
    jd = date.timestamp() / 86400.0 + 2440587.5 + 69.0 / 86400.0
    T = (jd - 2451545.0) / 36525.0
    L0 = n360(280.46646 + 36000.76983 * T)
    M = n360(357.52911 + 35999.05029 * T)
    ecc = 0.016708634 - 0.000042037 * T
    C = ((1.914602 - 0.004817 * T) * s(rad(M))
         + (0.019993 - 0.000101 * T) * s(rad(2 * M))
         + 0.000289 * s(rad(3 * M)))
    lsun = n360(L0 + C)
    nu = M + C
    Rau = 1.000001018 * (1 - ecc * ecc) / (1 + ecc * c(rad(nu)))
    Lp = n360(218.3164477 + 481267.88123421 * T)
    D = n360(297.8501921 + 445267.1114034 * T)
    Mm = n360(134.9633964 + 477198.8675055 * T)
    F = n360(93.2720950 + 483202.0175233 * T)
    lam = (Lp + 6.288774 * s(rad(Mm)) + 1.274027 * s(rad(2 * D - Mm))
           + 0.658314 * s(rad(2 * D)) + 0.213618 * s(rad(2 * Mm))
           - 0.185116 * s(rad(M)) - 0.114332 * s(rad(2 * F))
           + 0.058793 * s(rad(2 * D - 2 * Mm)) + 0.057066 * s(rad(2 * D - M - Mm))
           + 0.053322 * s(rad(2 * D + Mm)) + 0.045758 * s(rad(2 * D - M)))
    bet = (5.128122 * s(rad(F)) + 0.280602 * s(rad(Mm + F)) + 0.277693 * s(rad(Mm - F))
           + 0.173237 * s(rad(2 * D - F)) + 0.055413 * s(rad(2 * D - Mm + F))
           + 0.046271 * s(rad(2 * D - Mm - F)))
    dist = (385000.56 - 20905.355 * c(rad(Mm)) - 3699.111 * c(rad(2 * D - Mm))
            - 2955.968 * c(rad(2 * D)) - 569.925 * c(rad(2 * Mm)))
    I = 1.54242
    Om = n360(125.0445479 - 1934.1362891 * T)
    E = 1 - 0.002516 * T - 0.0000074 * T * T
    K1 = n360(119.75 + 131.849 * T)
    K2 = n360(72.56 + 20.186 * T)
    rho = (-0.02752 * c(rad(Mm)) - 0.02245 * s(rad(F)) + 0.00684 * c(rad(Mm - 2 * F))
           - 0.00293 * c(rad(2 * F)) - 0.00085 * c(rad(2 * (F - D)))
           - 0.00054 * c(rad(Mm - 2 * D)) - 0.00020 * s(rad(Mm + F))
           - 0.00020 * c(rad(Mm + 2 * F)) - 0.00020 * c(rad(Mm - F))
           + 0.00014 * c(rad(Mm + 2 * (F - D))))
    sigma = (-0.02816 * s(rad(Mm)) + 0.02244 * c(rad(F)) - 0.00682 * s(rad(Mm - 2 * F))
             - 0.00279 * s(rad(2 * F)) - 0.00083 * s(rad(2 * (F - D)))
             + 0.00069 * s(rad(Mm - 2 * D)) + 0.00040 * c(rad(Mm + F))
             - 0.00025 * s(rad(2 * Mm)) - 0.00023 * s(rad(Mm + 2 * F))
             + 0.00020 * c(rad(Mm - F)) + 0.00019 * s(rad(Mm - F))
             + 0.00013 * s(rad(Mm + 2 * (F - D))) - 0.00010 * c(rad(Mm - 3 * F)))
    tau = (0.02520 * s(rad(M)) * E + 0.00473 * s(rad(2 * (Mm - F))) - 0.00467 * s(rad(Mm))
           + 0.00396 * s(rad(K1)) + 0.00276 * s(rad(2 * (Mm - D))) + 0.00196 * s(rad(Om))
           - 0.00183 * c(rad(Mm - F)) + 0.00115 * s(rad(Mm - 2 * D))
           - 0.00096 * s(rad(Mm - D)) + 0.00046 * s(rad(2 * (F - D)))
           - 0.00039 * s(rad(Mm - F)) - 0.00032 * s(rad(Mm - M - D))
           + 0.00027 * s(rad(2 * (Mm - D) - M)) + 0.00023 * s(rad(K2))
           - 0.00014 * s(rad(2 * D)) + 0.00014 * c(rad(2 * (Mm - F)))
           - 0.00012 * s(rad(Mm - 2 * F)) - 0.00012 * s(rad(2 * Mm))
           + 0.00011 * s(rad(2 * (Mm - M - D))))
    W = lam - Om
    A = math.atan2(s(rad(W)) * c(rad(bet)) * c(rad(I)) - s(rad(bet)) * s(rad(I)),
                   c(rad(W)) * c(rad(bet)))
    lp = math.degrees(A) - F
    bp = math.degrees(math.asin(max(-1, min(1, -s(rad(W)) * c(rad(bet)) * s(rad(I)) - s(rad(bet)) * c(rad(I))))))
    lpp = -tau + (rho * math.cos(A) + sigma * math.sin(A)) * math.tan(rad(bp))
    bpp = sigma * math.cos(A) - rho * math.sin(A)
    return bp + bpp, wrap180(lp + lpp), dist, Rau


def earth_xyz(lat, lon, dist):
    a = math.radians(lat)
    b = math.radians(lon)
    return np.array([
        dist * math.cos(a) * math.cos(b),
        dist * math.sin(a),
        -dist * math.cos(a) * math.sin(b),
    ], dtype=np.float64)


@njit
def bilinear(dem, row, col):
    H, W = dem.shape
    if col < 0:
        col += W
    if col >= W:
        col -= W
    if row < 0:
        row = 0.0
    if row > H - 1:
        row = H - 1
    r0 = int(math.floor(row))
    c0 = int(math.floor(col))
    r1 = r0 + 1 if r0 + 1 < H else r0
    c1 = c0 + 1 if c0 + 1 < W else 0  # wrap longitude; polar caller must not rely on this
    fr = row - r0
    fc = col - c0
    v00 = dem[r0, c0]
    v10 = dem[r0, c1]
    v01 = dem[r1, c0]
    v11 = dem[r1, c1]
    return (v00 * (1 - fc) + v10 * fc) * (1 - fr) + (v01 * (1 - fc) + v11 * fc) * fr


@njit
def sample_m(lat, lon, pol, glob):
    """Elevation in metres. Polar raster inside the 80°S cap, global elsewhere."""
    if lat < -80.0:
        colat = 90.0 + lat
        r = 2.0 * R * math.tan(math.radians(colat) * 0.5)
        if r <= RMAX:
            x = r * math.sin(math.radians(lon))
            y = r * math.cos(math.radians(lon))
            N = pol.shape[0]
            u = (x + RMAX) / (2.0 * RMAX)
            v = (y + RMAX) / (2.0 * RMAX)
            col = u * N - 0.5
            row = (1.0 - v) * N - 0.5
            # clamp inside the polar image; do not wrap
            if col < 0:
                col = 0.0
            if row < 0:
                row = 0.0
            if col > N - 1:
                col = N - 1
            if row > N - 1:
                row = N - 1
            pix = bilinear_nowrap(pol, row, col)
            return DISP_LO + (pix / 255.0) * (DISP_HI - DISP_LO)
    H, W = glob.shape
    col = ((lon + 180.0) / 360.0) * W - 0.5
    row = ((90.0 - lat) / 180.0) * H - 0.5
    pix = bilinear(glob, row, col)
    return DISP_LO + (pix / 255.0) * (DISP_HI - DISP_LO)


@njit
def bilinear_nowrap(dem, row, col):
    H, W = dem.shape
    if row < 0:
        row = 0.0
    if col < 0:
        col = 0.0
    if row > H - 1:
        row = H - 1.0
    if col > W - 1:
        col = W - 1.0
    r0 = int(math.floor(row))
    c0 = int(math.floor(col))
    r1 = r0 + 1 if r0 + 1 < H else r0
    c1 = c0 + 1 if c0 + 1 < W else c0
    fr = row - r0
    fc = col - c0
    v00 = dem[r0, c0]
    v10 = dem[r0, c1]
    v01 = dem[r1, c0]
    v11 = dem[r1, c1]
    return (v00 * (1 - fc) + v10 * fc) * (1 - fr) + (v01 * (1 - fc) + v11 * fc) * fr


@njit
def latlon_of(v):
    nrm = math.sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2])
    lat = math.degrees(math.asin(max(-1.0, min(1.0, v[1] / nrm))))
    lon = math.degrees(math.atan2(-v[2], v[0]))
    return lat, lon


@njit
def enu(up):
    # up is unit. At the poles the Moon's north axis is parallel to up, so the
    # prime-meridian direction (+X, lon 0) is the reference "north".
    ref0 = 0.0
    ref1 = 1.0
    ref2 = 0.0
    if abs(up[1]) > 0.98:
        ref0 = 1.0
        ref1 = 0.0
        ref2 = 0.0
    # east = ref × up
    e0 = ref1 * up[2] - ref2 * up[1]
    e1 = ref2 * up[0] - ref0 * up[2]
    e2 = ref0 * up[1] - ref1 * up[0]
    en = math.sqrt(e0 * e0 + e1 * e1 + e2 * e2)
    e0 /= en
    e1 /= en
    e2 /= en
    # north = up × east
    n0 = up[1] * e2 - up[2] * e1
    n1 = up[2] * e0 - up[0] * e2
    n2 = up[0] * e1 - up[1] * e0
    return e0, e1, e2, n0, n1, n2


@njit
def rodrigues(v0, v1, v2, k0, k1, k2, theta):
    ct = math.cos(theta)
    st = math.sin(theta)
    kv = k0 * v0 + k1 * v1 + k2 * v2
    c0 = k1 * v2 - k2 * v1
    c1 = k2 * v0 - k0 * v2
    c2 = k0 * v1 - k1 * v0
    return (v0 * ct + c0 * st + k0 * kv * (1 - ct),
            v1 * ct + c1 * st + k1 * kv * (1 - ct),
            v2 * ct + c2 * st + k2 * kv * (1 - ct))


@njit(parallel=True)
def horizons(lats, lons, pol, glob):
    n = lats.shape[0]
    out = np.empty((n, NAZ), np.float32)
    for i in prange(n):
        lat = lats[i]
        lon = lons[i]
        hm = sample_m(lat, lon, pol, glob)
        rr = R + hm / 1000.0
        a = math.radians(lat)
        b = math.radians(lon)
        ca = math.cos(a)
        P0 = rr * ca * math.cos(b)
        P1 = rr * math.sin(a)
        P2 = -rr * ca * math.sin(b)
        pn = math.sqrt(P0 * P0 + P1 * P1 + P2 * P2)
        u0 = P0 / pn
        u1 = P1 / pn
        u2 = P2 / pn
        e0, e1, e2, n0, n1, n2 = enu((u0, u1, u2))
        for ai in range(NAZ):
            az = ai * (2.0 * math.pi / NAZ)
            hd0 = n0 * math.cos(az) + e0 * math.sin(az)
            hd1 = n1 * math.cos(az) + e1 * math.sin(az)
            hd2 = n2 * math.cos(az) + e2 * math.sin(az)
            # rotation axis = up × heading
            k0 = u1 * hd2 - u2 * hd1
            k1 = u2 * hd0 - u0 * hd2
            k2 = u0 * hd1 - u1 * hd0
            kn = math.sqrt(k0 * k0 + k1 * k1 + k2 * k2)
            k0 /= kn
            k1 /= kn
            k2 /= kn
            maxe = -90.0
            d = STEP_KM
            while d <= MAX_KM:
                theta = d / R
                q0, q1, q2 = rodrigues(u0, u1, u2, k0, k1, k2, theta)
                la, lo = latlon_of((q0, q1, q2))
                hq = sample_m(la, lo, pol, glob)
                rq = R + hq / 1000.0
                Q0 = q0 * rq
                Q1 = q1 * rq
                Q2 = q2 * rq
                vx = Q0 - P0
                vy = Q1 - P1
                vz = Q2 - P2
                vn = math.sqrt(vx * vx + vy * vy + vz * vz)
                se = (vx * u0 + vy * u1 + vz * u2) / vn
                if se > 1.0:
                    se = 1.0
                if se < -1.0:
                    se = -1.0
                el = math.degrees(math.asin(se))
                if el > maxe:
                    maxe = el
                d += STEP_KM
            out[i, ai] = maxe
    return out


def grid_global(h, w):
    # row 0 = north, matching the equirectangular displacement image
    lat = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    lon = -180.0 + (np.arange(w) + 0.5) / w * 360.0
    LON, LAT = np.meshgrid(lon, lat)
    return LAT.astype(np.float64).ravel(), LON.astype(np.float64).ravel()


def grid_polar(n):
    # pixel centres, row 0 = top = +Y in the stereographic plane = lon 0
    ii = np.arange(n)
    jj = np.arange(n)
    JJ, II = np.meshgrid(jj, ii)
    u = (JJ + 0.5) / n
    v = 1.0 - (II + 0.5) / n  # mesh v
    x = u * 2 * RMAX - RMAX
    y = v * 2 * RMAX - RMAX
    r = np.hypot(x, y)
    valid = r <= RMAX
    colat = 2.0 * np.degrees(np.arctan(np.minimum(r, RMAX) / (2.0 * R)))
    lat = colat - 90.0
    lon = np.degrees(np.arctan2(x, y))
    return lat.ravel(), lon.ravel(), valid.ravel()


def encode_frac(frac, valid):
    raw = np.zeros(frac.shape, np.uint8)
    ok = valid & np.isfinite(frac)
    raw[ok] = 1 + np.clip(np.rint(frac[ok] * 254.0), 0, 254).astype(np.uint8)
    return raw


def encode_margin(margin, valid):
    raw = np.zeros(margin.shape, np.uint8)
    ok = valid & np.isfinite(margin)
    t = (np.clip(margin[ok], -MARGIN_LIM, MARGIN_LIM) + MARGIN_LIM) / (2 * MARGIN_LIM)
    raw[ok] = 1 + np.clip(np.rint(t * 254.0), 0, 254).astype(np.uint8)
    return raw


def save_pair(name, raw_hw, hi_size, lo_size):
    im = Image.fromarray(raw_hw, mode="L")
    hi = im.resize(hi_size, Image.Resampling.NEAREST) if im.size != hi_size else im
    lo = im.resize(lo_size, Image.Resampling.NEAREST)
    for kind, img in (("hi", hi), ("lo", lo)):
        path = os.path.join(ROOT, "tex", kind, name)
        img.save(path, optimize=True)
        print("wrote", path, img.size)


def nearest_on(lat, lon, glat, glon, shape, valid):
    # glat/glon flat, row-major of shape
    h, w = shape
    # for global grids lat/lon are regular; handle polar by brute on the valid set only if small
    dlat = glat - lat
    # longitude difference
    dlon = (glon - lon + 180) % 360 - 180
    # crude local metric
    d = (dlat * 30.3) ** 2 + (dlon * 30.3 * np.cos(np.radians(lat))) ** 2
    d = np.where(valid, d, 1e18)
    return int(np.argmin(d))


def main():
    pol = np.array(Image.open(os.path.join(ROOT, "tex/hi/polar_disp.png")))
    glob = np.array(Image.open(os.path.join(ROOT, "tex/hi/moon_disp.png")))
    print("dem", pol.shape, glob.shape, pol.dtype)
    # elevation spot checks against LAYERSITE
    for name, (la, lo), expect in (
        ("sp", SITES["sp"], 1291),
        ("shack", SITES["shack"], -2788),
        ("ridge", SITES["ridge"], 1725),
        ("ap11", SITES["ap11"], -1922),
    ):
        hm = float(sample_m(la, lo, pol, glob))
        print(f"elev {name}: {hm:.0f} m  (app site card {expect} m)")

    # ephemeris
    dates = [T0 + timedelta(days=STEP_DAYS * i) for i in range(N_SAMP)]
    earth = np.empty((N_SAMP, 3), np.float64)
    lats_e = np.empty(N_SAMP)
    lons_e = np.empty(N_SAMP)
    dists = np.empty(N_SAMP)
    for i, dt in enumerate(dates):
        la, lo, dist, _rau = ephem_earth(dt)
        lats_e[i] = la
        lons_e[i] = lo
        dists[i] = dist
        earth[i] = earth_xyz(la, lo, dist)
    mean_v = earth.mean(axis=0)
    mean_dist = float(np.linalg.norm(mean_v))
    mlat, mlon = latlon_of(mean_v)
    # latlon_of is njit and returns a tuple
    mlat = float(mlat)
    mlon = float(mlon)
    ang = math.degrees(math.atan(6378.137 / float(np.mean(dists))))
    print(f"samples {N_SAMP} {dates[0].date()} .. {dates[-1].date()}")
    print(f"sub-Earth lat {lats_e.min():.2f}..{lats_e.max():.2f}  lon {lons_e.min():.2f}..{lons_e.max():.2f}")
    print(f"mean sub-Earth {mlat:.3f}°, {mlon:.3f}°  mean |R| {mean_dist:.0f} km  Earth radius angle {ang:.3f}°")

    # --- polar grid ---
    NP = 512
    plat, plon, pvalid = grid_polar(NP)
    print("polar horizon", NP, "valid", int(pvalid.sum()))
    ph = horizons(plat, plon, pol, glob)
    print("polar horizon done", float(np.nanmin(ph)), float(np.nanmax(ph)))

    # --- global grid (lo resolution; hi is a nearest upscale) ---
    GH, GW = 512, 1024
    glat, glon = grid_global(GH, GW)
    gvalid = np.ones(glat.shape, dtype=bool)
    print("global horizon", GH, GW)
    gh = horizons(glat, glon, pol, glob)
    print("global horizon done", float(gh.min()), float(gh.max()))

    def accumulate(lats, lons, hor, valid):
        n = lats.shape[0]
        # positions at the surface
        hm = np.empty(n, np.float64)
        # sample heights in python/numba loop — vectorised via a small njit
        hm = heights_of(lats, lons, pol, glob)
        rr = R + hm / 1000.0
        a = np.radians(lats)
        b = np.radians(lons)
        P = np.stack([
            rr * np.cos(a) * np.cos(b),
            rr * np.sin(a),
            -rr * np.cos(a) * np.sin(b),
        ], axis=1)
        pn = np.linalg.norm(P, axis=1)
        up = P / pn[:, None]
        # ENU. At |up·Y|>0.98 use +X as the north reference, matching enu().
        ref = np.zeros_like(P)
        polarish = np.abs(up[:, 1]) > 0.98
        ref[:, 1] = 1.0
        ref[polarish] = (1.0, 0.0, 0.0)
        east = np.cross(ref, up)
        east /= np.linalg.norm(east, axis=1)[:, None]
        north = np.cross(up, east)
        count = np.zeros(n, np.int32)
        # process epochs in chunks to limit temporaries
        for i0 in range(0, N_SAMP, 40):
            i1 = min(N_SAMP, i0 + 40)
            # (k, n, 3)
            E = earth[i0:i1]
            V = E[:, None, :] - P[None, :, :]
            vn = np.linalg.norm(V, axis=2)
            vhat = V / vn[:, :, None]
            se = np.clip(np.sum(vhat * up[None, :, :], axis=2), -1, 1)
            elev = np.degrees(np.arcsin(se))
            tang = vhat - up[None, :, :] * se[:, :, None]
            az = np.arctan2(np.sum(tang * east[None, :, :], axis=2),
                            np.sum(tang * north[None, :, :], axis=2))
            ai = np.floor(np.mod(az, 2 * np.pi) / (2 * np.pi) * NAZ).astype(np.int32) % NAZ
            # horizon lookup
            idx = np.arange(n)[None, :]
            h = hor[idx, ai]
            count += np.sum(elev > h, axis=0).astype(np.int32)
            print("  epochs", i1, "/", N_SAMP, flush=True)
        frac = count / N_SAMP
        # mean direction
        Ev = mean_v
        V = Ev[None, :] - P
        vn = np.linalg.norm(V, axis=1)
        vhat = V / vn[:, None]
        se = np.clip(np.sum(vhat * up, axis=1), -1, 1)
        elev = np.degrees(np.arcsin(se))
        tang = vhat - up * se[:, None]
        az = np.arctan2(np.sum(tang * east, axis=1), np.sum(tang * north, axis=1))
        ai = np.floor(np.mod(az, 2 * np.pi) / (2 * np.pi) * NAZ).astype(np.int32) % NAZ
        margin = elev - hor[np.arange(n), ai]
        frac = np.where(valid, frac, np.nan)
        margin = np.where(valid, margin, np.nan)
        return frac, margin

    print("accumulate polar")
    pf, pm = accumulate(plat, plon, ph, pvalid)
    print("frac polar", np.nanpercentile(pf, [1, 50, 99]), "margin", np.nanpercentile(pm, [1, 50, 99]))
    print("accumulate global")
    gf, gm = accumulate(glat, glon, gh, gvalid)
    print("frac global", np.nanpercentile(gf, [1, 50, 99]))

    pf_img = encode_frac(pf, pvalid).reshape(NP, NP)
    pm_img = encode_margin(pm, pvalid).reshape(NP, NP)
    gf_img = encode_frac(gf, gvalid).reshape(GH, GW)
    gm_img = encode_margin(gm, gvalid).reshape(GH, GW)
    save_pair("dte_polar.png", pf_img, (1024, 1024), (512, 512))
    save_pair("dteM_polar.png", pm_img, (1024, 1024), (512, 512))
    save_pair("dte_eq.png", gf_img, (2048, 1024), (1024, 512))
    save_pair("dteM_eq.png", gm_img, (2048, 1024), (512, 256))
    # lo global should be 1024×512 which IS the compute grid. save_pair lo resize
    # of a 1024-wide image to (1024, 512) is a no-op if we pass the compute size
    # as hi and half as lo. gf_img is (512, 1024) = (H, W). Image.size is (W, H)
    # = (1024, 512). hi (2048, 1024), lo (1024, 512). Good.
    # I passed lo global margin as (512, 256) by mistake in the call above for dteM.
    # Fix: lo textures are half of hi in each dimension.
    # dte_eq lo (1024, 512) is correct (half of 2048×1024).
    # dteM_eq I passed (512, 256) which is quarter. Rewrite lo properly.
    im = Image.fromarray(gm_img, mode="L").resize((1024, 512), Image.Resampling.NEAREST)
    im.save(os.path.join(ROOT, "tex/lo/dteM_eq.png"), optimize=True)
    print("rewrote lo dteM_eq", im.size)

    sites = {}
    for name, (la, lo) in SITES.items():
        if la < -80:
            i = nearest_on(la, lo, plat, plon, (NP, NP), pvalid)
            sites[name] = {"frac": round(float(pf[i]), 4), "margin": round(float(pm[i]), 2)}
        else:
            # regular global grid
            col = int(np.clip(math.floor(((lo + 180) / 360) * GW), 0, GW - 1))
            row = int(np.clip(math.floor(((90 - la) / 180) * GH), 0, GH - 1))
            i = row * GW + col
            sites[name] = {"frac": round(float(gf[i]), 4), "margin": round(float(gm[i]), 2)}
        print(f"site {name}: {sites[name]}")

    meta = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%d"),
        "samples": N_SAMP,
        "stepDays": STEP_DAYS,
        "t0": dates[0].strftime("%Y-%m-%d"),
        "t1": dates[-1].strftime("%Y-%m-%d"),
        "subLatMin": round(float(lats_e.min()), 2),
        "subLatMax": round(float(lats_e.max()), 2),
        "subLonMin": round(float(lons_e.min()), 2),
        "subLonMax": round(float(lons_e.max()), 2),
        "meanSubLat": round(mlat, 3),
        "meanSubLon": round(mlon, 3),
        "meanDistKm": round(float(np.mean(dists)), 0),
        "earthAngDeg": round(ang, 2),
        "naz": NAZ,
        "stepKm": STEP_KM,
        "maxKm": MAX_KM,
        "marginLim": MARGIN_LIM,
        "polarCompute": NP,
        "globalCompute": [GW, GH],
        "sites": sites,
    }
    out = os.path.join(ROOT, "data/earthvis.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
        f.write("\n")
    print("wrote", out)


@njit
def heights_of(lats, lons, pol, glob):
    n = lats.shape[0]
    out = np.empty(n, np.float64)
    for i in range(n):
        out[i] = sample_m(lats[i], lons[i], pol, glob)
    return out


if __name__ == "__main__":
    main()
