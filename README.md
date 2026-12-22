# SideEye: a sonar simulator

SideEye shows how sonar pictures come about. Choose a sonar, choose a place, put things into the
water, and watch what the instrument makes of it, next to the truth. It is made for hobbyists,
students and anyone who wants to understand what frequency, beam, pulse and geometry do.

![SideEye in the browser](docs/sideeye.png)

## Use it

Download [`sideeye.html`](sideeye.html) and open it with a double click. That is all: one file,
no installation, no internet connection, any current browser on a computer or phone. The 3D view
needs WebGL, which browsers have switched on normally; without it everything else still works.

(On GitHub, open the file and use "Download raw file".)

### Five sonars

| Type | What its picture shows |
|---|---|
| Side-scan | the bottom to both sides as a picture with shadows |
| Echo sounder | echogram: depth against track, and the raw echo of the current ping |
| Multibeam | water column of the current ping, and the strip of depths coloured by depth or by error |
| Forward-looking | range against bearing in a sector ahead of the boat |
| Swinging beam | one beam swept from side to side: echogram, sweep, and the zig-zag of soundings |

Places: flat, slope, mound, trench, river, river bend, scour hole at a pier, dunes, harbour with
quay wall, rocks, deep basin. Objects: fish, fish school, sphere, box, pipe, tyre, rope, chain,
wreck, pier, water plants, patches of other bottom.

### What you can do

* Start with the examples in the top row. Each comes with a sentence on what to look at.
* Move any control. A coarse picture follows, the full one a moment later. The question marks
  explain every control: hover, tap, or reach them with the Tab key.
* The first group holds the six most important settings of the sonar. "More" and "Expert" hold the
  rest, down to noise terms, bottom models and the rule by which the bottom is found.
* Drag objects in the view from above or in 3D; turn, lift, resize, duplicate, delete, undo.
* Point at any of the four views: the same spot is marked in the others, with the reported and the
  true depth.
* Press Play, and the boat sails while the picture builds up ping by ping.
* Side-scan: drag sideways from an echo to the end of its shadow to measure a height.
* Copy a link or save a small file with the whole scene, save the picture as PNG, export soundings
  or picture as CSV.
* Expert shows the sonar equation term by term for the marked spot.

Keys. View from above: arrows move the selected object (Shift: faster), N next, D duplicate, Delete
removes. 3D: arrows turn, + and - zoom, Shift with arrows moves, 0 resets. Sonar picture: arrows move
the marker, M measures a shadow, Escape clears. Ctrl+Z and Ctrl+Y undo and redo.

## The physics

One calculation serves all five sonars. For each ping the sound is followed to small pieces of the
bottom and to every object, in three dimensions and with what hides what. Each piece returns energy,
and everything that arrives at the same moment is added up:

    EL = SL + PG - 40 log r - 2 alpha r + BP + S + 10 log A     bottom, piece by piece
    EL = SL + PG - 40 log r - 2 alpha r + BP + TS               fish
    SNR = EL - (NL + 10 log B - DI)

Then come noise, grain and the search for the bottom.

| Part | Model | Source |
|---|---|---|
| Sonar equation | as above; source level 210 dB re 1 uPa at 1 m unless changed | Urick (1983), *Principles of Underwater Sound* |
| Absorption | boric acid, magnesium sulphate, pure water; 35 g/kg salt and pH 8, or fresh water | Francois and Garrison (1982) |
| Speed of sound | from temperature, salinity, depth | Medwin (1975) |
| Layers | Snell's law; circles in every layer with an even gradient; the instrument assumes straight rays with the speed at its head | textbook, e.g. Urick |
| Noise | wind noise, thermal noise, receiver noise | Coates (1990); Mellen (1952) |
| Round beams | (2 J1(x) / x)^2, used out and back, side lobes included; bell curve and ideal cone to choose | Urick |
| Line beams | (sin x / x)^2, main lobe; multibeam: narrow along the track on the way out, across it on the way back, wider by 1 / cos when steered | Urick |
| Tone | detail c T / 2, noise bandwidth 1 / T | |
| Chirp | after a matched filter: detail c / (2 B), gain 10 log(B T), deaf while sending | |
| Bottom, simple | Lambert's law and tilted facets, one number per bottom | |
| Bottom, by frequency | small-bump perturbation theory, Kirchhoff part near the vertical, volume scattering; mud and sand | Jackson, Winebrenner and Ishimaru (1986); Mourad and Jackson (1989) |
| Fish | length to target strength from above and from the side, or from above at 38 kHz | Love (1971), *Fishery Bulletin* 69(4), eqs. 10 and 12; Foote (1987) |
| Solid objects | the same surface law summed over the lit side; a ball returns R^2 a^2 / 4 from its glint | Kirchhoff limit |
| Grain | exponential spread, as in every coherent sonar | |
| Bottom search | first rise, strongest point, centre of the echo, or first echo above a level | common instrument practice |

**A wide beam on a slope** reports the nearest point inside the beam, not the one on its axis:

    r = H cos(s) / cos(n - s)     s: slope, n: s itself, or the beam edge nearest to it

so the depth comes out too shallow. The same happens when a beam leans over a flat bottom. The page
draws reported against true depth, and the tests check the calculation against this formula.

**A sonar on a leaning shaft.** The swinging beam can turn about an axis along the boat, or sit on a
shaft that leans aft by an angle L, at the same angle to it. It then looks straight down in the middle,
and turning the shaft by t moves the beam

    2 asin(sin(L) sin(t / 2))     off the vertical

along an arc that bends aft. With L = 30 and t = 45 degrees that is 22 degrees; the strip is 0.76 times
as wide as the water below the sonar is deep, and its edges lie 0.14 times that depth behind the
middle. This is the start setting of the type, with a smooth motion of 1.5 swings to and fro per
second. The tests check the direction against a rotation about the shaft.

### What is simplified

* One way out, one way back: no echoes by way of the surface, no second bottom echo.
* The boat runs straight and level. No yaw, roll or heave. Depths count from the sonar, which hangs at
  the surface or, for the swinging beam, a little below it.
* The swinging sonar turns on the spot and stands still during each ping. A real one on a leaning shaft
  moves on a small circle, and its beam turns a little between sending and hearing.
* Bottom strengths are typical values; real bottoms of the same name differ by 5 dB and more. The
  numbers for mud and sand in the roughness model are rounded typical ones. That model is published
  for 10 to 100 kHz, is extrapolated above, and is used here without averaging over large slopes.
  Its Kirchhoff part is tested against the exact integral; the perturbation and volume parts are
  checked for size and trend only, not against the tables of the original reports. The formulas and
  sediment numbers were written down without the original report (APL-UW TR 9407) at hand; corrections
  are welcome.
  Gravel and rock always use the simple law, which does not change with frequency.
* Fish are points. Between "from above" and "from the side", and towards head and tail, the page
  uses its own simple rule. Fish throw no shadow.
* Objects are simple solids with a slightly rough surface. Large flat steel plates glint more in life.
* Water layers do not change from place to place. Rays that turn back up are not followed.
* The multibeam finds the bottom by echo strength only, without the phase method real ones add for
  the outer beams.
* Side lobes are left out for line beams and for the chirp in range.
* Ghosts of older pings appear for side-scan, echo sounder and swinging beam only.
* Many pings are drawn as averaged or thinned lines (more than 640 per picture).

It is meant for learning, not for planning a survey.

## Tests

    node --test

Needs Node (tried with version 22), no packages, no build step: the tests take the physics out of the
`<script id="engine">` block of `sideeye.html`, so they check exactly what the page runs. Among others:

* absorption against published tables (ICES Cooperative Research Report 326, table 3.6; Pinkerton 1947)
* range, half power beam width, first zero and side lobe of the disc, chirp width against a numerical
  matched filter
* bottom echo against the integral of the sonar equation, sphere strength in every sonar type, fish by
  length, arch of a passing fish
* slope and lean errors against the formula above, multibeam depths on planes
* leaning shaft: beam direction, place of the soundings and depth error
* bent rays against circles, and the curl they give a flat bottom
* the Kirchhoff part of the bottom model against its integral
* side-scan: shadows, centring, ghosts, texture, and the geometry of the older Python version

`python tests/compare_with_python.py` (needs numpy) renews the reference values of the last point.

## The older Python version

    pip install -r requirements.txt
    streamlit run sonar_app.py

`sonar_app.py` and the notebook are the first version, side-scan to starboard only, kept for reference.
Its geometry agrees with the page to three range cells (15 cm) or better. These points are wrong there:

| In `sonar_app.py` | Effect |
|---|---|
| Magnesium term of the absorption about 3000 times too small, boric term zero | At 100 kHz in sea water 2.6 instead of 37 dB/km, at 600 kHz 93 instead of 161. Right only for fresh water |
| Rays carry no footprint area | The bottom loses an extra 9 dB each time the range doubles |
| Vertical beam applied one way only | 3 dB instead of 6 dB down at the edge of the beam |
| Along-track smearing not centred, and a box instead of a beam | Everything moves along the track by half the beam: 0.4 m at 66 m with the default settings |
| Noise fixed at 50 dB | Does not depend on frequency, pulse length or beam |
| Ghost echoes only as a text | The picture stays clean however fast the pings follow |
| Texture drawn anew for each ping and range cell | The bottom looks like noise instead of ground |
| Objects have no heading, boxes no sides along the track | The view angle along the track has no effect on the echo |
| Gap warning compares with the beam at the far edge | Gaps near the track, where the beam is narrowest, go unnoticed |

## License

MIT License
