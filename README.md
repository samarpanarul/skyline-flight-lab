# Skyline Flight Lab

A browser-based flight and engine simulator, with an engine health prediction model behind it.

This is a demonstration project. It uses simulated data and generic, illustrative aircraft values. It is not for real flight operations, maintenance decisions or engineering certification.

## What's here

| Folder | What it contains |
|---|---|
| `site/` | The website: a home page (`index.html`) and the flight and engine simulator (`sim.html`). Open `index.html` through a local web server. |
| `engine-health-rul/` | Remaining-useful-life (RUL) models trained on NASA's C-MAPSS simulated engine data, plus a parametric 3D turbofan model built in Blender. |

## Run the site

    cd site
    python3 -m http.server 8000

Then open http://localhost:8000/index.html. The 3D library loads from unpkg, so an internet connection is needed.

## Run the models

See [engine-health-rul/README.md](engine-health-rul/README.md). The NASA dataset is not included in this repository, so the README explains how to download it.

## Licence and data

- **Code:** MIT licence. See [LICENSE](LICENSE).
- The C-MAPSS dataset comes from NASA. Check its licence on the [NASA dataset page](https://data.nasa.gov/dataset/cmapss-jet-engine-simulated-data) before reuse.
- The plane icon in the logo is adapted from Google's Material Icons (Apache License 2.0). A notice is in `site/index.html`, and the full Apache 2.0 text is in [THIRD_PARTY/APACHE-2.0.txt](THIRD_PARTY/APACHE-2.0.txt).
- Photos are not included. The diagrams are original drawings.
