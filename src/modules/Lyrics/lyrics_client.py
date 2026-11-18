"""Searches the lyrics of a song on LRCLIB (https://lrclib.net)"""

import requests

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, red_highlighted

SEARCH_URL = "https://lrclib.net/api/search"
USER_AGENT = "UltraSinger (https://github.com/rakuri255/UltraSinger)"
UNKNOWN_ARTIST = "Unknown Artist"


def search_lyrics(title: str, artist: str = None, duration: float = None) -> str | None:
    """Search the lyrics of a song. Of several versions the one closest to the duration (seconds) wins."""
    params = {"track_name": title}
    if artist and artist != UNKNOWN_ARTIST:
        params["artist_name"] = artist

    try:
        response = requests.get(SEARCH_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
        response.raise_for_status()
        records = response.json()
    except (requests.RequestException, ValueError) as error:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Lyrics search failed:')} {error}")
        return None

    records = [record for record in records if record.get("plainLyrics") and not record.get("instrumental")]
    if not records:
        return None
    if duration is not None:
        records.sort(key=lambda record: abs((record.get("duration") or 0) - duration))

    record = records[0]
    found_name = f"{record.get('artistName')} - {record.get('trackName')}"
    print(f"{ULTRASINGER_HEAD} Found lyrics on {blue_highlighted('LRCLIB')}: {blue_highlighted(found_name)}")
    # Synced lyrics have a time stamp in front of every line
    return record.get("syncedLyrics") or record["plainLyrics"]
