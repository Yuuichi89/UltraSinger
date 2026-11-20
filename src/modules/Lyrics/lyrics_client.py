"""Searches the lyrics of a song on LRCLIB (https://lrclib.net)"""

import requests

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, red_highlighted

SEARCH_URL = "https://lrclib.net/api/search"
USER_AGENT = "UltraSinger (https://github.com/rakuri255/UltraSinger)"
UNKNOWN_ARTIST = "Unknown Artist"


# Often there are several versions of the lyrics of a song. Only what was heard can tell which one fits
MAX_VERSIONS = 3


def search_lyrics(title: str, artist: str = None, duration: float = None) -> list[str]:
    """Search the lyrics of a song.

    Returns the versions of the lyrics that were found, at most MAX_VERSIONS: the ones of
    the recordings whose duration (seconds) is the closest.
    """
    params = {"track_name": title}
    if artist and artist != UNKNOWN_ARTIST:
        params["artist_name"] = artist

    try:
        response = requests.get(SEARCH_URL, params=params, headers={"User-Agent": USER_AGENT}, timeout=20)
        response.raise_for_status()
        records = response.json()
    except (requests.RequestException, ValueError) as error:
        print(f"{ULTRASINGER_HEAD} {red_highlighted('Lyrics search failed:')} {error}")
        return []

    records = [record for record in records if record.get("plainLyrics") and not record.get("instrumental")]
    if duration is not None:
        records.sort(key=lambda record: abs((record.get("duration") or 0) - duration))

    versions = []
    for record in records:
        # Synced lyrics have a time stamp in front of every line
        lyrics = record.get("syncedLyrics") or record["plainLyrics"]
        if lyrics not in versions and len(versions) < MAX_VERSIONS:
            found_name = f"{record.get('artistName')} - {record.get('trackName')}"
            print(f"{ULTRASINGER_HEAD} Found lyrics on {blue_highlighted('LRCLIB')}: {blue_highlighted(found_name)}")
            versions.append(lyrics)
    return versions
