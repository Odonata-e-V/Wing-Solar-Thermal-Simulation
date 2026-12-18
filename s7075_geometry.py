"""
s7075_geometry.py – Exact UIUC Selig S7075 airfoil geometry & wing cross-section metrics.

Coordinates from the UIUC Airfoil Data Site (Selig S7075, t/c = 9.0% at 29% chord,
max camber = 2.8% at 46.8% chord). Used for the Odonata e.V. Atlantic Solar UAV
inner wing (constant chord c = 0.535 m from root to 70% half-span).
"""
from __future__ import annotations

import numpy as np

# Raw UIUC Selig format: upper surface TE (1,0) -> LE (0,0) -> lower surface TE (1,0)
_S7075_RAW = np.array([
    [1.00000,  0.00000],
    [0.99811,  0.00030],
    [0.99262,  0.00130],
    [0.98384,  0.00301],
    [0.97189,  0.00532],
    [0.95689,  0.00825],
    [0.93906,  0.01183],
    [0.91865,  0.01599],
    [0.89590,  0.02064],
    [0.87105,  0.02565],
    [0.84435,  0.03084],
    [0.81590,  0.03603],
    [0.78585,  0.04114],
    [0.75438,  0.04596],
    [0.72152,  0.05039],
    [0.68736,  0.05452],
    [0.65213,  0.05833],
    [0.61605,  0.06181],
    [0.57936,  0.06492],
    [0.54228,  0.06762],
    [0.50502,  0.06988],
    [0.46782,  0.07165],
    [0.43086,  0.07290],
    [0.39436,  0.07362],
    [0.35853,  0.07377],
    [0.32355,  0.07334],
    [0.28961,  0.07232],
    [0.25690,  0.07072],
    [0.22556,  0.06854],
    [0.19578,  0.06579],
    [0.16769,  0.06249],
    [0.14143,  0.05868],
    [0.11714,  0.05438],
    [0.09490,  0.04963],
    [0.07485,  0.04451],
    [0.05704,  0.03906],
    [0.04155,  0.03336],
    [0.02846,  0.02751],
    [0.01783,  0.02158],
    [0.00974,  0.01572],
    [0.00426,  0.00983],
    [0.00112,  0.00396],
    [0.00012, -0.00127],
    [0.00205, -0.00532],
    [0.00740, -0.00861],
    [0.01586, -0.01154],
    [0.02736, -0.01403],
    [0.04182, -0.01616],
    [0.05915, -0.01785],
    [0.07927, -0.01912],
    [0.10208, -0.01997],
    [0.12746, -0.02041],
    [0.15527, -0.02049],
    [0.18536, -0.02022],
    [0.21756, -0.01965],
    [0.25167, -0.01880],
    [0.28749, -0.01774],
    [0.32478, -0.01649],
    [0.36331, -0.01510],
    [0.40283, -0.01360],
    [0.44306, -0.01205],
    [0.48375, -0.01047],
    [0.52460, -0.00889],
    [0.56534, -0.00734],
    [0.60568, -0.00584],
    [0.64532, -0.00438],
    [0.68397, -0.00291],
    [0.72149, -0.00140],
    [0.75769,  0.00009],
    [0.79235,  0.00160],
    [0.82543,  0.00301],
    [0.85679,  0.00399],
    [0.88582,  0.00420],
    [0.91190,  0.00378],
    [0.93478,  0.00312],
    [0.95435,  0.00237],
    [0.97053,  0.00163],
    [0.98322,  0.00099],
    [0.99243,  0.00051],
    [0.99808,  0.00016],
    [1.00000,  0.00000],
], dtype=float)


def get_s7075_surfaces(chord_m: float = 0.535):
    """
    Return upper and lower surface coordinates (x, y) in meters, both ordered from LE to TE.
    """
    le_idx = int(np.argmin(_S7075_RAW[:, 0]))
    upper = _S7075_RAW[: le_idx + 1][::-1] * chord_m
    lower = _S7075_RAW[le_idx:] * chord_m
    return upper, lower


def _arc_length(pts: np.ndarray) -> float:
    d = np.diff(pts, axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def section_metrics(
    chord_m: float = 0.535,
    spar_width_m: float = 0.061,
    spar_height_m: float = 0.046,
    spar_shape: str = "rectangle",
    spar_x_frac: float = 0.30,
    skin_thickness_m: float = 0.0008,
) -> dict:
    """
    Compute exact geometric thermal parameters for a 1 m spanwise slice of the S7075 wing.

    Parameters
    ----------
    chord_m : float
        Wing chord [m]. Default 0.535 m (constant-chord root section up to 70% half-span [DS]).
    spar_width_m : float
        Outer spar width [m] (60 mm inner + 2*0.5 mm CFRP wall = 61 mm).
    spar_height_m : float
        Outer spar height [m] (45 mm inner + 2*0.5 mm CFRP wall = 46 mm).
    spar_shape : str
        'rectangle' or 'ellipse'.
    spar_x_frac : float
        Chordwise center of spar (default 0.30, near max thickness at 0.29c).
    skin_thickness_m : float
        Average composite skin thickness [m] (used to estimate interior cavity volume).
    """
    upper, lower = get_s7075_surfaces(chord_m)

    # Interpolate upper & lower onto common chord grid for thickness and area
    x_grid = np.linspace(0.0, chord_m, 1000)
    y_up = np.interp(x_grid, upper[:, 0], upper[:, 1])
    y_lo = np.interp(x_grid, lower[:, 0], lower[:, 1])
    thickness = np.maximum(y_up - y_lo, 0.0)

    _trapezoid = getattr(np, "trapezoid", None) or np.trapz
    area_outer = float(_trapezoid(thickness, x_grid))
    s_top = _arc_length(upper)
    s_bot = _arc_length(lower)

    # Interior area after subtracting skin thickness around perimeter
    area_inner_total = max(area_outer - skin_thickness_m * (s_top + s_bot), 0.5 * area_outer)

    # Spar outer cross-sectional area & perimeter
    if spar_shape == "rectangle":
        area_spar = spar_width_m * spar_height_m
        perim_spar = 2.0 * (spar_width_m + spar_height_m)
        # Side webs exposed to cavity air (top & bottom close to/touching wing skins)
        perim_spar_sides = 2.0 * spar_height_m
        perim_spar_caps = 2.0 * spar_width_m
    elif spar_shape == "ellipse":
        a, b = spar_width_m / 2.0, spar_height_m / 2.0
        area_spar = float(np.pi * a * b)
        perim_spar = float(np.pi * (3 * (a + b) - np.sqrt((3 * a + b) * (a + 3 * b))))
        # Roughly 60% side walls facing cavity air, 40% near top/bottom skin
        perim_spar_sides = 0.65 * perim_spar
        perim_spar_caps = 0.35 * perim_spar
    else:
        raise ValueError(f"Unknown spar_shape: {spar_shape}")

    area_air = max(area_inner_total - area_spar, 1e-4)

    # Local airfoil thickness at spar position
    x_spar = spar_x_frac * chord_m
    y_up_spar = float(np.interp(x_spar, x_grid, y_up))
    y_lo_spar = float(np.interp(x_spar, x_grid, y_lo))
    t_at_spar = y_up_spar - y_lo_spar
    y_mid_spar = 0.5 * (y_up_spar + y_lo_spar)

    # Mean cavity height (used as characteristic length H for Rayleigh number)
    # Excluding spar width and thin trailing-edge wedge (< 3 mm)
    cavity_mask = (thickness > 0.003) & ((x_grid < x_spar - spar_width_m / 2) | (x_grid > x_spar + spar_width_m / 2))
    mean_cavity_height = float(np.mean(thickness[cavity_mask])) if np.any(cavity_mask) else area_air / chord_m

    max_t = float(np.max(thickness))
    x_max_t = float(x_grid[int(np.argmax(thickness))])

    return dict(
        chord_m=chord_m,
        max_thickness_m=max_t,
        x_max_thickness_frac=x_max_t / chord_m,
        t_at_spar_m=t_at_spar,
        y_mid_spar_m=y_mid_spar,
        s_top_m=s_top,
        s_bot_m=s_bot,
        area_outer_m2=area_outer,
        area_inner_total_m2=area_inner_total,
        area_spar_m2=area_spar,
        area_air_m2=area_air,
        perim_spar_m=perim_spar,
        perim_spar_sides_m=perim_spar_sides,
        perim_spar_caps_m=perim_spar_caps,
        mean_cavity_height_m=mean_cavity_height,
        spar_width_m=spar_width_m,
        spar_height_m=spar_height_m,
        spar_x_m=x_spar,
        spar_shape=spar_shape,
        upper_xy=upper,
        lower_xy=lower,
    )


if __name__ == "__main__":
    m = section_metrics()
    print("Profil: S7075")
    print("Sehnenlaenge [mm]:", round(m["chord_m"] * 1000, 1))
    print("Max. Dicke [mm]:", round(m["max_thickness_m"] * 1000, 2))
    print("Position max. Dicke x/c:", round(m["x_max_thickness_frac"], 3))
    print("Dicke am Holm [mm]:", round(m["t_at_spar_m"] * 1000, 2))
    print("Bogenlaenge oben [mm]:", round(m["s_top_m"] * 1000, 1))
    print("Bogenlaenge unten [mm]:", round(m["s_bot_m"] * 1000, 1))
    print("Aussenflaeche [cm2]:", round(m["area_outer_m2"] * 1e4, 2))
    print("Freies Luftvolumen [L/m]:", round(m["area_air_m2"] * 1000, 2))
    print("Mittlere Hohlraumhoehe [mm]:", round(m["mean_cavity_height_m"] * 1000, 1))
