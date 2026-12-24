import argparse

from . import clean, download, weather

COMMANDS = {
    "registry": download.registry,
    "pm10": download.pm10,
    "clean": clean.build,
    "weather-history": weather.history,
    "weather-forecasts": weather.forecasts,
}


def data() -> None:
    p = argparse.ArgumentParser(prog="smog-data", description="Download and prepare the open data.")
    p.add_argument("what", choices=list(COMMANDS))
    COMMANDS[p.parse_args().what]()
