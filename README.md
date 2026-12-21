# SideEye: a side-scan sonar simulator

SideEye shows how a side-scan sonar picture comes about. Change the sonar, the boat or the
bottom, and the picture changes with it. It is made for hobbyists who want to understand what
frequency, pulse length, beam, tilt, speed and ping rate do to a picture.

![SideEye in the browser](docs/sideeye.png)

## Use it

Download [`sideeye.html`](sideeye.html) and open it with a double click. That is all: one file,
no installation, no internet connection, any current browser on a computer or phone.

(On GitHub, open the file and use "Download raw file".)

**`sideeye.html` is the current version.** The older Python app `sonar_app.py` and the notebook
stay in this repository for reference; see [The older Python version](#the-older-python-version).

### What you can do

* Start with the examples in the top row. Each comes with a sentence on what to look at.
* Move any control. A coarse picture follows at once, the full one a moment later.
* Add spheres, boxes, pipes, tyres, ropes, chains, a wreck and patches of other bottom, and drag
  them in the view from above.
* Point at the sonar picture: the same spot is marked in the side view and in the view from above.
* Drag sideways from an echo to the end of its shadow to measure how high the object stands.
* Switch between slant range (as recorded) and ground range (water column removed).
* **Copy link** puts the whole set-up into the address, **Save picture** writes a PNG.

Keyboard: in the view from above, arrow keys move the selected object (with Shift: bigger steps),
N selects the next one, Delete removes it. In the sonar picture, arrow keys move the marker,
M starts and ends a shadow measurement, Escape clears it.

## The physics

For each ping, a fan of slices across the horizontal beam is followed to the bottom and to every
object in three dimensions. What arrives at the same moment is added up as energy:

    EL = SL - 2 TL + S + 10 log10(A)          echo of the bottom
    EL = SL - 2 TL + TS                       echo of an object
    SNR = EL - (NL + 10 log10(1/tau) - DI)    echo against noise

| Part | Formula |
|---|---|
| Source level SL | 210 dB re 1 uPa at 1 m, on the axis |
| Transmission loss TL | 20 log10(r) + alpha r, one way |
| Absorption alpha | Francois and Garrison (1982): boric acid, magnesium sulphate and pure water. Sea water has 35 g/kg salt and pH 8, fresh water none |
| Speed of sound c | Medwin (1975), from temperature, salinity and depth |
| Range resolution | c tau / 2, with pulse length tau = cycles / frequency |
| Area A seen at once | r theta (c tau / 2) r / y, with ground distance y. A longer pulse therefore gives a stronger bottom echo |
| Beam along the track | sinc^2 of an evenly driven line, used twice (out and back), main lobe only. Half power width 0.64 lambda / L out and back; close to the sonar the strip is about as wide as half the array |
| Beam in elevation | Gaussian, used twice, with side lobes at -28 dB one way |
| Bottom strength S | Lambert's law mu cos^2 plus tilted-facet reflection near the vertical |
| Object strength TS | the same law, summed over the lit surface. A ball of radius a gives R^2 a^2 / 4 from its glint |
| Noise NL | wind noise at 5 m/s plus thermal noise -15 + 20 log10(f in kHz), plus 10 dB for the receiver |
| Haze | volume scattering of particles in the water, adjustable |
| Grain (speckle) | exponential spread of the intensity, as in every coherent sonar, calmer where several cells are averaged |
| Ghosts | an echo of an older ping appears at r - c / (2 x ping rate) |
| Height from the shadow | H x (end - top) / end in slant range, on a flat bottom |

Texture, bumps and ripples belong to the ground, so neighbouring pings see the same bottom.

### What is simplified

* Sound travels in straight lines; layered water would bend it.
* No echoes by way of the surface, or between object and bottom. Shadows are a little too clean.
* The boat runs straight and level: no yaw, roll or heave.
* Bottom strengths are typical values and do not change with frequency. Real bottoms of the same
  name differ by 5 dB and more.
* Objects are simple solids with a slightly rough surface. Large flat steel plates glint more in life.
* The pulse is a plain tone, not a sweep (chirp).
* Along-track side lobes, fish, bubbles and other sonars are missing.
* The gain curve is an ideal one, and the sonar sits at the water surface.
* With more than 640 pings in the picture, neighbouring pings are drawn as one averaged line.

It is meant for learning, not for planning a survey.

## Tests

    node --test

Needs Node (tried with version 22), no packages. The tests take the physics out of the `<script id="engine">` block of
`sideeye.html`, so they check exactly what the page runs; there is no build step. They cover
absorption against published values, travel time, shadow geometry, beam width, centring along the
track, energy on different grids, pulse length, grain, ghosts, damaged links, and the geometry of the
Python version. `python tests/compare_with_python.py` (needs numpy) renews the reference values.

Sources of the published values: ICES Cooperative Research Report 326 (2015), table 3.6, for sea
water; Pinkerton (1947) for pure water.

## The older Python version

    pip install -r requirements.txt
    streamlit run sonar_app.py

Its geometry is right: echoes and shadows of a sphere and a box agree with the HTML version to three
range cells (15 cm) or better. These points are wrong there and corrected in `sideeye.html`:

| In `sonar_app.py` | Effect |
|---|---|
| Magnesium term of the absorption about 3000 times too small, boric term zero | At 100 kHz in sea water 2.6 instead of 37 dB/km, at 600 kHz 93 instead of 161. The result is right only for fresh water |
| Rays carry no footprint area | The bottom loses an extra 9 dB each time the range doubles |
| Vertical beam applied one way only | 3 dB instead of 6 dB down at the edge of the beam |
| Along-track smearing not centred, and a box instead of a beam | Everything moves along the track by half the beam: 0.4 m at 66 m with the default settings |
| Noise fixed at 50 dB | Does not depend on frequency, pulse length or beam |
| Ghost echoes only as a text | The picture stays clean however fast the pings follow |
| Texture drawn anew for each ping and range cell | The bottom looks like noise instead of ground |
| Objects have no heading, boxes no sides along the track, spheres ignore the along-track part of their surface | The view angle along the track has no effect on the echo |
| Gap warning compares with the beam at the far edge | Gaps near the track, where the beam is narrowest, go unnoticed |

## License

MIT License
