from datetime import datetime, timezone
import numpy as np
import pandas as pd

def compute_astrology_features(dates: pd.Series) -> pd.DataFrame:
    """
    Generate mathematically rigorous, highly accurate geocentric planetary longitudes,
    retrograde flags, moon phases, zodiac signs, and major aspects using 
    high-precision Keplerian orbital elements (J2000) and Meeus's lunar perturbations.
    """
    print("Generating high-precision astrology features (Keplerian orbits, retrogrades, aspects, zodiacs)...")
    
    # J2000.0 epoch: Jan 1, 2000 12:00 UTC (Julian Date: 2451545.0)
    epoch = datetime(2000, 1, 1, 12, 0, tzinfo=timezone.utc)
    
    # Days since J2000.0
    d = (dates - epoch).dt.total_seconds() / 86400.0
    # Julian centuries since J2000.0 (used for orbital rates and precession)
    T = d / 36525.0
    
    features = pd.DataFrame(index=dates.index)
    
    # -------------------------------------------------------------------------
    # 1. High-Precision Keplerian Orbital Elements & Rates (JPL J2000 Table 1)
    # -------------------------------------------------------------------------
    # Format: { Planet: [a0, a_dot, e0, e_dot, i0, i_dot, L0, L_dot, peri0, peri_dot, node0, node_dot] }
    # a: Semi-major axis (AU, AU/Cy)
    # e: Eccentricity (rad, rad/Cy)
    # I: Inclination (deg, deg/Cy)
    # L: Mean Longitude (deg, deg/Cy)
    # peri: Longitude of perihelion (deg, deg/Cy)
    # node: Longitude of ascending node (deg, deg/Cy)
    # -------------------------------------------------------------------------
    elements = {
        "Mercury": [0.38709927, 0.00000037, 0.020563593, 0.00001906, 7.00497902, -0.00594749, 252.25032350, 149472.67411175, 77.45779628, 0.16047689, 48.33076593, -0.12534081],
        "Venus":   [0.72333566, 0.00000390, 0.00677672, -0.00004107, 3.39467605, -0.00078890, 181.97909950, 58517.81538729, 131.60246718, 0.00268329, 76.67984255, -0.27769418],
        "Earth":   [1.00000261, 0.00000562, 0.01671123, -0.00004392, -0.00001531, -0.01294668, 100.46457166, 35999.37244981, 102.93768193, 0.32327364, 0.0, 0.0],
        "Mars":    [1.52371034, 0.00001847, 0.09339410, 0.00007882, 1.84969142, -0.00813131, -4.55343205, 19140.30268499, -23.94362959, 0.44441088, 49.55953891, -0.29257343],
        "Jupiter": [5.20288700, -0.00011607, 0.04838624, -0.00013253, 1.30439695, -0.00183714, 34.39644051, 3034.74612775, 14.72847983, 0.21252668, 100.47390909, 0.20469106],
        "Saturn":  [9.53667594, -0.00125060, 0.05386179, -0.00050991, 2.48599187, 0.00193609, 49.95424423, 1222.49362201, 92.59887831, -0.41897216, 113.66242448, -0.28867794]
    }
    
    # Heliocentric 3D coordinates (x, y, z) for each planet
    helio_pos = {}
    
    for name, el in elements.items():
        # Compute elements at epoch T
        a = el[0] + el[1] * T
        e = el[2] + el[3] * T
        I = np.radians(el[4] + el[5] * T)
        L = np.radians(el[6] + el[7] * T)
        peri = np.radians(el[8] + el[9] * T)
        node = np.radians(el[10] + el[11] * T)
        
        # Mean anomaly M
        M = (L - peri) % (2 * np.pi)
        
        # Solve Kepler's Equation: E - e*sin(E) = M
        # Using a highly accurate Newton-Raphson solver
        E = M.copy()
        for _ in range(5):
            E -= (E - e * np.sin(E) - M) / (1.0 - e * np.cos(E))
            
        # Heliocentric coordinates in orbital plane
        x_orb = a * (np.cos(E) - e)
        y_orb = a * np.sqrt(1.0 - e**2) * np.sin(E)
        
        # Transform to 3D J2000 ecliptic coordinates
        omega = peri - node
        cos_node, sin_node = np.cos(node), np.sin(node)
        cos_omega, sin_omega = np.cos(omega), np.sin(omega)
        cos_I, sin_I = np.cos(I), np.sin(I)
        
        x = x_orb * (cos_node * cos_omega - sin_node * sin_omega * cos_I) - y_orb * (cos_node * sin_omega + sin_node * cos_omega * cos_I)
        y = x_orb * (sin_node * cos_omega + cos_node * sin_omega * cos_I) - y_orb * (sin_node * sin_omega - cos_node * cos_omega * cos_I)
        z = x_orb * (sin_omega * sin_I) + y_orb * (cos_omega * sin_I)
        
        helio_pos[name] = (x, y, z)
        
    # -------------------------------------------------------------------------
    # 2. Compute Geocentric Longitudes (relative to Earth)
    # -------------------------------------------------------------------------
    geo = {}
    x_E, y_E, z_E = helio_pos["Earth"]
    
    # Sun geocentric longitude (Earth heliocentric longitude + pi)
    geo["Sun"] = np.arctan2(-y_E, -x_E) % (2 * np.pi)
    
    for name in ["Mercury", "Venus", "Mars", "Jupiter", "Saturn"]:
        x_P, y_P, z_P = helio_pos[name]
        
        # Geocentric vector
        x_G = x_P - x_E
        y_G = y_P - y_E
        
        geo[name] = np.arctan2(y_G, x_G) % (2 * np.pi)
        
    # -------------------------------------------------------------------------
    # 3. High-Precision Moon Geocentric Longitude (Jean Meeus, Ch. 47)
    # -------------------------------------------------------------------------
    # Fundamental arguments (degrees -> radians)
    Lp = np.radians((218.3165 + 481267.8813 * T) % 360.0)  # Moon mean longitude
    D  = np.radians((297.8502 + 445267.1115 * T) % 360.0)  # Mean elongation
    M  = np.radians((357.5291 + 35999.0503 * T) % 360.0)   # Sun mean anomaly
    Mp = np.radians((134.9634 + 477198.8676 * T) % 360.0)  # Moon mean anomaly
    F  = np.radians((93.2720 + 483202.0175 * T) % 360.0)   # Argument of latitude
    
    # Sum the 8 largest periodic perturbation terms (Meeus/ELP2000)
    sum_l = (
        6288774 * np.sin(Mp)               # Major elliptical inequality
        + 1274027 * np.sin(2*D - Mp)       # Evection
        + 658314 * np.sin(2*D)             # Variation
        + 213618 * np.sin(2*Mp)            # Elliptical term
        - 185116 * np.sin(M)               # Annual equation
        - 114332 * np.sin(2*F)             # Reduction to ecliptic
        + 58793 * np.sin(2*D - M - Mp)
        + 57066 * np.sin(2*D - M)
    )
    
    geo["Moon"] = (Lp + np.radians(sum_l / 1000000.0)) % (2 * np.pi)
    
    # -------------------------------------------------------------------------
    # 4. Generate Sine/Cosine features for geocentric longitudes
    # -------------------------------------------------------------------------
    for name, lons in geo.items():
        features[f"{name}_lon_sin"] = np.sin(lons)
        features[f"{name}_lon_cos"] = np.cos(lons)
        
    # -------------------------------------------------------------------------
    # 5. Geocentric Retrograde flags (d_lon/dt < 0)
    # -------------------------------------------------------------------------
    for name in ["Mercury", "Venus", "Mars", "Jupiter", "Saturn"]:
        lon = geo[name]
        lon_diff = np.diff(lon, prepend=lon[0])
        # Handle 2pi wrap-around
        lon_diff = (lon_diff + np.pi) % (2 * np.pi) - np.pi
        features[f"{name}_retrograde"] = (lon_diff < 0).astype(float)
        
    # -------------------------------------------------------------------------
    # 6. Moon Phase Features
    # -------------------------------------------------------------------------
    # Elongation angle = Moon longitude - Sun longitude
    moon_phase_angle = (geo["Moon"] - geo["Sun"]) % (2 * np.pi)
    features["moon_phase"] = 0.5 * (1.0 - np.cos(moon_phase_angle))
    features["moon_phase_sin"] = np.sin(moon_phase_angle)
    features["moon_phase_cos"] = np.cos(moon_phase_angle)
    
    # -------------------------------------------------------------------------
    # 7. Planetary Aspects (Angular distances between major bodies)
    # -------------------------------------------------------------------------
    bodies = ["Sun", "Moon", "Mercury", "Venus", "Mars", "Jupiter", "Saturn"]
    for i in range(len(bodies)):
        for j in range(i + 1, len(bodies)):
            b1, b2 = bodies[i], bodies[j]
            diff = (geo[b1] - geo[b2]) % (2 * np.pi)
            
            # Conjunction (0 deg)
            features[f"aspect_{b1}_{b2}_conjunction"] = np.cos(diff)
            # Opposition (180 deg)
            features[f"aspect_{b1}_{b2}_opposition"] = -np.cos(diff)
            # Trine (120 deg)
            features[f"aspect_{b1}_{b2}_trine"] = np.cos(3.0 * diff)
            # Square (90 deg)
            features[f"aspect_{b1}_{b2}_square"] = -np.cos(4.0 * diff)
            # Sextile (60 deg)
            features[f"aspect_{b1}_{b2}_sextile"] = np.cos(6.0 * diff)
            
    # -------------------------------------------------------------------------
    # 8. Zodiac Signs (One-Hot Encoded)
    # -------------------------------------------------------------------------
    zodiac_signs = [
        "Aries", "Taurus", "Gemini", "Cancer", "Leo", "Virgo",
        "Libra", "Scorpio", "Sagittarius", "Capricorn", "Aquarius", "Pisces"
    ]
    for name in ["Sun", "Moon", "Mercury"]:
        lon_deg = np.degrees(geo[name])
        sign_idx = (lon_deg // 30.0).astype(int) % 12
        for idx, sign in enumerate(zodiac_signs):
            features[f"{name}_sign_{sign}"] = (sign_idx == idx).astype(float)
            
    return features
