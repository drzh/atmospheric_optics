"""Reproduce the synthetic A–H physics comparison."""

import argparse
import json
import math

from features.extraction import compute_features
from optics_models.corona import predict_solar_corona
from optics_models.halo import predict_halo, predict_parhelia
from optics_models.rainbow import predict_rainbow
from optics_models.scattering import predict_crepuscular_rays
from weather_sources.snapshots import estimate_ice_presence_signal


def normalized_depth(depth):
    return 1 - math.exp(-depth / 5)


def features(weather, elevation=30):
    return compute_features(weather, {"elevation": elevation, "azimuth": 180})


def comparison():
    base = {
        "cloud_cover_high": .9, "cloud_optical_thickness": normalized_depth(1), "temp_250": -45,
    }
    icy = {**base, "ice_250mb": estimate_ice_presence_signal(2e-5)}
    scores = {
        "A halo": predict_halo(features(icy)),
        "A parhelia": predict_parhelia(features(icy)),
        "B zero ice": predict_halo(features({**base, "ice_250mb": estimate_ice_presence_signal(0)})),
        "B trace ice": predict_halo(features({**base, "ice_250mb": estimate_ice_presence_signal(1e-7)})),
        "C zero COD support": features({**icy, "cloud_optical_thickness": 0})["thin_cirrus"],
        "C COD 1 support": features(icy)["thin_cirrus"],
    }
    for elevation in (20, 45, 60):
        scores[f"D geometry {elevation}"] = predict_halo(
            features(icy, elevation), return_components=True,
        ).geometry
    for depth in (1, 10, 50):
        scores[f"E rainbow COD {depth}"] = predict_rainbow(features({
            "precipitation": 1, "cloud_optical_thickness": normalized_depth(depth),
        }, 20))
    scores["F low overcast rainbow"] = predict_rainbow(features({
        "cloud_cover_total": 1, "cloud_cover_high": 0, "humidity_250": 30, "precipitation": .5,
    }, 20))
    for name, weather in (("missing", {}), ("uniform", {"cloud_cover_grid": [.5, .5]})):
        scores[f"G corona {name}"] = predict_solar_corona(features({
            "cloud_optical_thickness": normalized_depth(.12), **weather,
        }))
    scores["H crepuscular rays"] = predict_crepuscular_rays(features({
        "cloud_cover_total": .5, "cloud_cover_high": 0, "cloud_optical_thickness": normalized_depth(.02),
        "cloud_cover_low": .5, "cloud_variability": .5,
    }, 6))
    return scores


def main(argv=None):
    argparse.ArgumentParser(description=__doc__).parse_args(argv)
    print(json.dumps(comparison()))


if __name__ == "__main__":
    main()
