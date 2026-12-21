"""Runs the ray kernel of sonar_app.py on two simple scenes and stores where it
puts the echoes and shadows, so that engine.test.mjs can compare the HTML version
with it. Needs numpy only. Run it again after a change to sonar_app.py:

    python tests/compare_with_python.py
"""
import json
import pathlib
import sys
import types

import numpy as np

here = pathlib.Path(__file__).resolve().parent
source = (here.parent / "sonar_app.py").read_text(encoding="utf-8")
source = source.split("# PART 5: STREAMLIT UI")[0]          # physics only, no page

fake = types.ModuleType("streamlit")
fake.set_page_config = lambda **kw: None
sys.modules["streamlit"] = fake
for name in ("matplotlib", "matplotlib.pyplot", "matplotlib.patches", "matplotlib.gridspec"):
    sys.modules.setdefault(name, types.ModuleType(name))
sys.modules["matplotlib.gridspec"].GridSpec = object
app = {"__name__": "sideeye_physics"}
exec(compile(source, "sonar_app.py", "exec"), app)

DEPTH, FREQ, CYCLES, TILT, BEAM, RANGE = 15.0, 600.0, 40, 46.0, 36.0, 40.0
medium = app["OceanMedium"](depth_m=DEPTH)
sonar = app["SonarSystem"](FREQ, BEAM, 0.215, CYCLES, TILT, RANGE, medium)


def ping(target):
    """One ping, exactly abeam of the target, without texture."""
    bins = int(RANGE / sonar.dr)
    half = sonar.bw_vert_rad / 2 * 1.1
    angles = np.linspace(sonar.tilt_rad - half, sonar.tilt_rad + half, 1500)
    gains = 10 * np.log10(np.array([sonar.get_beam_sensitivity(a - sonar.tilt_rad) for a in angles]) + 1e-9)
    r = np.arange(1, bins + 3) * sonar.dr
    loss = 40 * np.log10(r) + 2 * medium.get_absorption_db_per_km(FREQ) / 1000 * r
    rows = np.array([target], dtype=float) if target else np.zeros((0, 5))
    return app["simulate_rays_kernel"](1, angles, gains, loss, 0.15, sonar.dr, RANGE, DEPTH, 0, rows,
                                       np.ones((1, bins)), np.zeros((1, bins)), -28.0, 15.0, 210.0, sonar.k)[0]


out = {"depth": DEPTH, "freq": FREQ, "cycles": CYCLES, "tilt": TILT, "beam": BEAM, "range": RANGE,
       "aperture": 0.215, "temp": 15, "soundSpeed": medium.c, "rangeStep": sonar.dr, "scenes": []}
bare = ping(None)
lit = np.nonzero(bare > 0)[0]
for name, y, size, lift in (("sphere", 10.0, 1.0, 4.0), ("box", 12.0, 1.0, 0.0)):
    e = ping([1 if name == "box" else 0, 0.0, y, size, lift])
    first = np.nonzero((e > 0) & (np.abs(e - bare) > 1e-6 * bare.max()))[0][0]
    dark = np.nonzero((e < 1e-3 * bare) & (bare > 0))[0]
    out["scenes"].append({"type": name, "y": y, "size": size, "lift": lift, "firstEcho": first * sonar.dr,
                          "shadowFrom": dark[0] * sonar.dr, "shadowTo": dark[-1] * sonar.dr})

# The along-track smearing of the old version: where does a single bright ping end up?
width = 9
line = np.zeros(41)
line[20] = 1
smeared = np.convolve(line, np.ones(width) / width, mode="full")[:41]
out["smearWidth"] = width
out["smearShift"] = float((smeared * np.arange(41)).sum() / smeared.sum() - 20)
(here / "python_reference.json").write_text(json.dumps(out, indent=1, default=float) + "\n", encoding="utf-8")
print(json.dumps(out, indent=1, default=float))
