"""
weather_data.py - Laedt die ERA5-Mai-Temperaturen (Madeira -> Martinique).

Liest ERA5_Corridor_May.zip aus ../001 Holm wärmeleitung/daten/ERA5/
und gibt eine Interpolationsfunktion T(h) [°C] sowie die Ozeantemperatur T_sea [°C] zurueck.
"""
import csv
import io
import zipfile
from pathlib import Path
import numpy as np

LOCAL_ERA5_MAY = Path(__file__).resolve().parent / "daten" / "ERA5_Corridor_May.zip"
PARENT_ERA5_MAY = (
    Path(__file__).resolve().parent.parent
    / "001 Holm wärmeleitung"
    / "daten"
    / "ERA5"
    / "ERA5_Corridor_May.zip"
)

if LOCAL_ERA5_MAY.exists():
    DEFAULT_ERA5_MAY = LOCAL_ERA5_MAY
else:
    DEFAULT_ERA5_MAY = PARENT_ERA5_MAY


def load_era5_may(statistic="p5", zip_path=DEFAULT_ERA5_MAY):
    """
    Gibt (T_of_h, T_sea_C, label) fuer die ERA5-Mai-Daten zurueck.
    statistic: 'p5' (kalter 5%-Fall) oder 'mean' (Mittelwert).
    """
    p = Path(zip_path)

    # Falls ZIP nicht gefunden wird, feste Tabellenwerte nutzen
    if not p.exists():
        h_pts = np.array([2.0, 1600.0, 3000.0, 5000.0])
        if statistic == "mean":
            t_pts = np.array([21.2, 12.5, 5.3, -7.5])
        else:
            t_pts = np.array([19.8, 10.1, 3.0, -10.5])

        def T_of_h_fallback(h):
            return float(np.interp(h, h_pts, t_pts))

        return T_of_h_fallback, float(t_pts[0]), "ERA5 May " + statistic + " (Tabelle)"

    # Dateien aus dem ZIP-Archiv einlesen
    ground = {}
    levels = {}

    with zipfile.ZipFile(p) as z:
        single_name = None
        pressure_name = None
        for name in z.namelist():
            if name.endswith("single_levels.csv"):
                single_name = name
            if name.endswith("pressure_levels.csv"):
                pressure_name = name

        # Bodentemperatur (2 m)
        with z.open(single_name) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, "utf-8"))
            for row in reader:
                time_key = row["time"]
                ground[time_key] = float(row["t2m"]) - 273.15

        # Druckniveaus (850 hPa und 500 hPa)
        with z.open(pressure_name) as f:
            reader = csv.DictReader(io.TextIOWrapper(f, "utf-8"))
            for row in reader:
                time_key = row["time"]
                p_level = float(row["pressure_level"])
                temp_C = float(row["t"]) - 273.15
                height_m = float(row["z"]) / 9.80665

                if time_key not in levels:
                    levels[time_key] = {}
                levels[time_key][p_level] = (temp_C, height_m)

    # Hoehenprofil von 0 bis 5000 m alle 50 m interpolieren
    heights = np.arange(0.0, 5001.0, 50.0)
    all_profiles = []

    for time_key in levels:
        lv = levels[time_key]
        if (time_key in ground) and (850.0 in lv) and (500.0 in lv):
            h_points = [2.0, lv[850.0][1], lv[500.0][1]]
            t_points = [ground[time_key], lv[850.0][0], lv[500.0][0]]
            profile = np.interp(heights, h_points, t_points)
            all_profiles.append(profile)

    arr = np.asarray(all_profiles, dtype=float)

    if statistic == "mean":
        final_profile = arr.mean(axis=0)
    else:
        percentile_value = float(statistic.lstrip("p"))
        final_profile = np.percentile(arr, percentile_value, axis=0)

    def T_of_h(h):
        return float(np.interp(h, heights, final_profile))

    T_sea_C = float(final_profile[0])
    label = "ERA5 May " + statistic
    return T_of_h, T_sea_C, label
