# HyRAM+ Physics API

A FastAPI service that wraps Sandia National Laboratories' HyRAM+ toolkit
(https://github.com/sandialabs/hyram) and exposes fuel release consequence
calculations over HTTP. Given a release scenario, it computes mass flow, jet
dispersion, plume concentrations and jet fire radiation, and returns the
results as JSON together with static and interactive plots.

## What it computes

- Mass flow rate through an orifice, including choked flow detection and
  discharge coefficient.
- Jet dispersion: distance to the lower flammability limit (LFL), downstream
  and streamline distances, for horizontal, vertical and angled releases.
- Plume mole fraction grids from the HyRAM+ plume model.
- Jet fire: radiative heat flux at user-defined distances, visible flame
  length, radiant fraction, and the distance at which each heat flux
  threshold is crossed.
- Hazard thresholds with standard labels: 1.577 kW/m² (property line),
  4.732 kW/m² (personnel hazard), 25.237 kW/m² (equipment damage).
  Custom thresholds are supported.
- Plots: Matplotlib figures returned as base64 PNG, an interactive Plotly
  jet fire chart returned as HTML, and the native HyRAM+ plume, temperature
  and heat flux PNGs.

## Supported fuels and nozzle models

Fuels: hydrogen, methane, propane.

Nozzle models: YuceilOtugen (default), Birch, Birch2, EwanMoodie, Molkov.

## Endpoints

| Method | Path | Description |
| --- | --- | --- |
| GET | / | Service info and links |
| GET | /models | Available nozzle models and fuels |
| GET | /health | Health check used by Render |
| POST | /analyze | Full numerical result as JSON |
| POST | /analyze/interactive | Interactive Plotly jet fire chart as HTML |
| POST | /analyze/full?dpi=150 | JSON results plus base64 static plots, native HyRAM+ plots and interactive HTML |
| POST | /batch | Run up to 10 scenarios, returns per-scenario results and errors |

Interactive API documentation is available at /docs and /redoc when the
service is running.

## Request parameters

All analysis endpoints accept the same JSON body:

| Field | Default | Range | Unit |
| --- | --- | --- | --- |
| species | required | hydrogen, methane, propane | - |
| d_orifice_mm | required | 0-100 | mm |
| P_tank_bar | 700 | 0-1000 | bar |
| T_tank_K | 298.15 | 200-400 | K |
| P_ambient_Pa | 101325 | 50000-120000 | Pa |
| T_ambient_K | 298.15 | 250-320 | K |
| Cd | 0.85 | 0.1-1.0 | - |
| rel_angle_deg | 0 | -90 to 90 | degrees |
| rel_humidity | 0.89 | 0-1 | fraction |
| nozzle_model | YuceilOtugen | see above | - |
| heat_flux_contours | [1.577, 4.732, 25.237] | positive values | kW/m² |
| query_distance_m | 5.0 | 0.1-500 | m |

## Run locally

Requires Python 3.11.

    pip install -r requirements.txt
    uvicorn hyram_physics_decoupled_v1_0:app --host 0.0.0.0 --port 10000

Running the module directly, `python hyram_physics_decoupled_v1_0.py`, starts
an interactive command-line interview instead of the web service. The CLI can
also run a batch of scenarios from a JSON file and write a summary CSV.

## Docker

    docker build -t hyram-api .
    docker run -p 10000:10000 hyram-api

## Deploy on Render

render.yaml is included. It installs the requirements, starts uvicorn on the
$PORT environment variable and uses /health as the health check path. The
Dockerfile is an alternative for Docker-based deploys.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| PORT | 10000 | Port uvicorn listens on |
| ALLOWED_ORIGINS | empty | Comma-separated browser origins allowed by CORS |
| LOG_LEVEL | INFO | Python logging level |

CORS is closed by default. Set ALLOWED_ORIGINS to your frontend origin, for
example https://yourname.github.io, before calling the API from a browser.

## Tests

    pip install -r requirements.txt -r requirements-dev.txt
    pytest -q

The tests cover request validation, scalar conversion, fire result unpacking
and threshold interpolation. They do not run the physics engines. The
GitHub Actions workflow in .github/workflows/ci.yml runs the same checks on
every push.

## Example

    curl -X POST https://your-service.onrender.com/analyze \
      -H "Content-Type: application/json" \
      -d '{
        "species": "hydrogen",
        "d_orifice_mm": 3,
        "P_tank_bar": 700,
        "query_distance_m": 5
      }'

The response contains the echoed configuration, mass flow rate in kg/s and
g/s, choked status, dispersion distances, flame properties, heat flux values
at the query distances, and threshold distances.

## Project structure

The application lives in a single module, hyram_physics_decoupled_v1_0.py,
organised in layers:

- Data structures: ScenarioConfig and the result dataclasses.
- Physics engines: MassFlowAnalyzer, DispersionAnalyzer, PlumeAnalyzer,
  JetFireAnalyzer.
- Workflow: HyRAMWorkflow chains the engines into one AnalysisResult.
- Visualization: VisualizationEngine builds the static and interactive figures.
- Presentation: the FastAPI routes and the interactive CLI.

## Limitations

- No authentication or rate limiting. Treat this as a development or internal
  service, not a public production API.
- Calculations are CPU-heavy and synchronous. Batch requests are capped at 10
  scenarios and run sequentially.
- The code uses private HyRAM+ internals (hyram.phys._comps,
  hyram.phys._fuel_props, Jet._contourdata), so it is pinned to hyram==6.1
  and may break on HyRAM+ upgrades.
- Results are engineering estimates from simplified models. Verify them
  before using them for safety decisions.

## License

No license file has been added to this repository yet. HyRAM+ itself is
developed by Sandia National Laboratories; see its own repository for its
license and citation terms.
