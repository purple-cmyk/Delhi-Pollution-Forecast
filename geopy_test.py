import requests
from geopy.geocoders import Nominatim
from geopy.extra.rate_limiter import RateLimiter
from geopy.point import Point


# ==============================================================================
# 1. CLIENT INITIALIZATION (All Nominatim Constructor Options)
# ==============================================================================
def create_nominatim_client(
    user_agent: str,
    domain: str = "nominatim.openstreetmap.org",
    scheme: str = "https",
    timeout: int = 10,
    proxies: dict | None = None,
):
    """
    Initialize the Nominatim geocoder with full configuration options.
    Note: Replace `user_agent` with your app name and real contact email.
    """
    return Nominatim(
        user_agent=user_agent,
        domain=domain,        # Change if pointing to a self-hosted Nominatim instance
        scheme=scheme,        # "https" or "http"
        timeout=timeout,      # Request timeout in seconds
        proxies=proxies,      # e.g., {"https": "http://127.0.0.1:8080"}
    )


# ==============================================================================
# 2. FORWARD GEOCODING (/search) — Free-form & Structured Queries
# ==============================================================================
def forward_geocode(
    geolocator: Nominatim,
    query: str | dict,
    *,
    exactly_one: bool = True,
    limit: int | None = None,
    addressdetails: bool = True,
    language: str | bool = "en",
    geometry: str | None = None,
    extratags: bool = True,
    namedetails: bool = True,
    zoom: int | None = None,
    viewbox: list[tuple[float, float]] | None = None,
    bounded: bool = False,
    country_codes: str | list[str] | None = None,
    featuretype: str | None = None,
    timeout: int | None = None,
):
    kwargs = {
        "exactly_one": exactly_one,
        "addressdetails": addressdetails,
        "language": language,
        "extratags": extratags,
        "namedetails": namedetails,
        "bounded": bounded,
    }
    if limit is not None:
        kwargs["limit"] = limit
    if geometry is not None:
        kwargs["geometry"] = geometry
    if zoom is not None:
        kwargs["zoom"] = zoom
    if viewbox is not None:
        kwargs["viewbox"] = viewbox
    if country_codes is not None:
        kwargs["country_codes"] = country_codes
    if featuretype is not None:
        kwargs["featuretype"] = featuretype
    if timeout is not None:
        kwargs["timeout"] = timeout

    return geolocator.geocode(query, **kwargs)
# ==============================================================================
# 3. REVERSE GEOCODING (/reverse) — Coordinates to Address & Metadata
# ==============================================================================
def reverse_geocode(
    geolocator: Nominatim,
    coords: tuple[float, float] | list[float] | str | Point,
    *,
    exactly_one: bool = True,
    language: str | bool = "en",
    addressdetails: bool = True,
    zoom: int | None = None,
    namedetails: bool = True,
    extratags: bool = True,
    layer: str | None = None,
    timeout: int | None = None,
):
    """
    Convert (latitude, longitude) coordinates into an address and OSM object details.

    Parameters:
    - coords: (lat, lon) tuple, "lat, lon" string, or geopy.point.Point.
    - zoom: Granularity from 3 (country) to 18 (building/house number).
    - layer: Filter by OSM data layer: "address", "poi", "railway", "natural", "manmade".
    """
    kwargs = {
        "exactly_one": exactly_one,
        "language": language,
        "addressdetails": addressdetails,
        "namedetails": namedetails,
        "extratags": extratags,
    }
    if zoom is not None:
        kwargs["zoom"] = zoom
    if layer is not None:
        kwargs["layer"] = layer
    if timeout is not None:
        kwargs["timeout"] = timeout

    return geolocator.reverse(coords, **kwargs)


# ==============================================================================
# 4. BATCH GEOCODING WITH AUTOMATIC RATE LIMITING (1 req/sec policy)
# ==============================================================================
def batch_geocode(
    geolocator: Nominatim,
    queries: list[str | dict],
    min_delay_seconds: float = 1.1,
    max_retries: int = 2,
):
    """
    Safely geocode a list of addresses while respecting Nominatim's 1 req/sec rule.
    """
    rate_limited_geocode = RateLimiter(
        geolocator.geocode,
        min_delay_seconds=min_delay_seconds,
        max_retries=max_retries,
        swallow_exceptions=True,
    )
    return [rate_limited_geocode(q, addressdetails=True) for q in queries]


# ==============================================================================
# 5. OSM OBJECT LOOKUP (/lookup) & SERVER STATUS (/status)
#    (Nominatim endpoints not wrapped directly by geopy's Nominatim class)
# ==============================================================================
def lookup_osm_ids(
    osm_ids: list[str],
    user_agent: str,
    domain: str = "nominatim.openstreetmap.org",
    addressdetails: bool = True,
    extratags: bool = True,
    namedetails: bool = True,
    polygon_geojson: bool = False,
):
    """
    Fetch details directly by OSM IDs.
    Each ID must be prefixed with N (Node), W (Way), or R (Relation).
    Example: ["R146656", "W50637691", "N240109189"]
    """
    url = f"https://{domain}/lookup"
    params = {
        "osm_ids": ",".join(osm_ids),
        "format": "jsonv2",
        "addressdetails": int(addressdetails),
        "extratags": int(extratags),
        "namedetails": int(namedetails),
        "polygon_geojson": int(polygon_geojson),
    }
    headers = {"User-Agent": user_agent}
    response = requests.get(url, params=params, headers=headers, timeout=10)
    response.raise_for_status()
    return response.json()


def get_server_status(
    user_agent: str,
    domain: str = "nominatim.openstreetmap.org",
):
    """
    Check Nominatim API health, database last-updated timestamp, and software version.
    """
    url = f"https://{domain}/status"
    response = requests.get(
        url,
        params={"format": "json"},
        headers={"User-Agent": user_agent},
        timeout=10,
    )
    response.raise_for_status()
    return response.json()


# ==============================================================================
# 6. HELPER TO EXTRACT ALL FIELDS FROM A GEOPY LOCATION OBJECT
# ==============================================================================
def parse_location_details(location) -> dict:
    """
    Extract every standard and raw attribute returned by Nominatim.
    """
    if not location:
        return {}

    raw = location.raw
    return {
        "display_name": location.address,
        "latitude": location.latitude,
        "longitude": location.longitude,
        "altitude": location.altitude,
        "place_id": raw.get("place_id"),
        "osm_type": raw.get("osm_type"),          # node, way, or relation
        "osm_id": raw.get("osm_id"),
        "category_class": raw.get("class"),       # e.g., tourism, highway, amenity
        "type": raw.get("type"),                  # e.g., monument, primary, cafe
        "importance": raw.get("importance"),      # Relevance ranking score (0 to 1)
        "boundingbox": raw.get("boundingbox"),    # [south_lat, north_lat, west_lon, east_lon]
        "address_breakdown": raw.get("address"),  # Requires addressdetails=True
        "extratags": raw.get("extratags"),        # Requires extratags=True
        "namedetails": raw.get("namedetails"),    # Requires namedetails=True
        "geojson": raw.get("geojson"),            # Requires geometry="geojson"
        "wkt": raw.get("geotext"),                # Requires geometry="wkt"
        "svg": raw.get("svg"),                    # Requires geometry="svg"
    }


# ==============================================================================
# EXAMPLE USAGE
# ==============================================================================
if __name__ == "__main__":
    USER_AGENT = "RouteMapperApp/1.0 (your_real_email@gmail.com)"
    client = create_nominatim_client(user_agent=USER_AGENT)

    # 1. Free-form forward geocode with GeoJSON boundary + extra tags
    loc = forward_geocode(
        client,
        "India Gate, New Delhi",
        geometry="geojson",
        country_codes="in",
    )
    print("Forward Geocode:", parse_location_details(loc))

    # 2. Structured forward geocode (more accurate than free-form strings)
    structured_loc = forward_geocode(
        client,
        {"city": "New Delhi", "state": "Delhi", "country": "India", "postalcode": "110001"},
        featuretype="settlement",
    )
    print("Structured Geocode:", structured_loc.latitude, structured_loc.longitude)

    # 3. Multiple results bounded inside a geographic box
    cafes = forward_geocode(
        client,
        "cafe",
        exactly_one=False,
        limit=5,
        viewbox=[(28.60, 77.20), (28.64, 77.25)],
        bounded=True,
    )
    print(f"Found {len(cafes or [])} bounded results")

    # 4. Reverse geocode at building-level zoom (18)
    rev = reverse_geocode(client, (28.6129, 77.2295), zoom=18, layer="poi")
    print("Reverse Geocode:", parse_location_details(rev))

    # 5. Direct OSM ID lookup (e.g., Relation 146656 = New Delhi / Delhi)
    lookup_data = lookup_osm_ids(["R1942586"], user_agent=USER_AGENT)
    print("OSM ID Lookup:", lookup_data[0]["display_name"] if lookup_data else None)

    # 6. Server status
    print("Server Status:", get_server_status(user_agent=USER_AGENT))