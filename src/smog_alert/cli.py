import argparse

from . import cams, clean, download, live, weather

COMMANDS = {
    "registry": download.registry,
    "pm10": download.pm10,
    "clean": clean.build,
    "weather-history": weather.history,
    "weather-forecasts": weather.forecasts,
    "bundle": live.bundle,
    "forecast": live.run,
    "cams-test": cams.test,
    "cams": cams.download,
    "cams-clean": cams.clean,
}


def data() -> None:
    p = argparse.ArgumentParser(prog="smog-data", description="Download and prepare the open data.")
    p.add_argument("what", choices=list(COMMANDS))
    COMMANDS[p.parse_args().what]()
