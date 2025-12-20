import math

# WGS84 ellipsoid defining parameters
a = 6378137.0
f = 1.0 / 298.25722356

# Derived ellipsoid parameters
e = math.sqrt(f * (2 - f))
b = a * (1 - f)

def geod2ecef(lat, lon, h):
    """Convert geodetic coordinates to ECEF position."""
    
    # Convert to radians
    lat_r = math.pi * lat / 180.0
    lon_r = math.pi * lon / 180.0
    # M&C Eq. 2.73
    esl = e * math.sin(lat_r)
    N = a / math.sqrt(1 - esl * esl)
    
    # M&C Eq. 2.74
    x = (N + h) * math.cos(lat_r) * math.cos(lon_r)
    y = (N + h) * math.cos(lat_r) * math.sin(lon_r)
    z = (N * (1 - e * e) + h) * math.sin(lat_r)
    
    return x, y, z

def ecef2geod(x, y, z):
    """Convert ECEF position to geodetic coordinates.

    This is quite inaccurate, an iterative solver might be better.
    """
    b2 = b * b
    # M&C Eq. 2.77
    e2 = e * e
    eps2 = e2 / (1 - e2)
    rho2 = x * x + y * y
    p = abs(z) / eps2
    s = rho2 / (e2 * eps2)
    q = p*p - b*b + s
    u = p / math.sqrt(q)
    v = b2 * u * u / q
    P = 27 * v * s /q
    Q = math.pow(math.sqrt(P + 1) + math.sqrt(P), 2/3)
    t = (1 + Q + 1/Q) / 6
    c = math.sqrt(u*u - 1 + 2*t)
    w = (c - u) / 2
    d = math.copysign(math.sqrt(q) * (w + math.sqrt(math.sqrt(t*t + v) - u*w - 0.5*t -0.25)), z)
    N = a * math.sqrt(1 + eps2 * d * d / b2)
    lat = math.asin((e2 + 1) * d / N)
    lon = math.atan2(y, x)
    h = math.sqrt(rho2) * math.cos(lat) + z * math.sin(lat) - a*a / N

    # Convert to degrees
    lat_d = 180.0 * lat / math.pi
    lon_d = 180.0 * lon / math.pi
    
    return lat_d, lon_d, h


if __name__ == "__main__":
    # M&C Problem 2.6
    print(ecef2geod(*geod2ecef(60, 25, 5000)))
    
    