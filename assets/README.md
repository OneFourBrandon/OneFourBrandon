# Profile graphics

Every graphic is a real 2D fluid simulation: a dark wind tunnel or tank with luminous dye, plus a black data bar like a CFD readout.

## How it works

- **Flow** (`fluid.py`): a D2Q9 lattice Boltzmann solver in NumPy with BGK collisions and a Smagorinsky eddy viscosity. The eddy viscosity keeps it stable at Reynolds numbers in the hundreds to low thousands, where vortex shedding gets interesting. Obstacles such as letters, cards, a house or terrain are bounce-back walls rasterized from the same shapes that are drawn on top. Flow enters on the left at a fixed velocity and leaves on the right. The ScanAir drone and the activity tank add body forces: rotor downwash in one, and buoyancy plus a vent updraft in the other.
- **Dye**: passive tracers on a grid 2 to 3 times finer than the lattice, advected with a MacCormack scheme and a min/max limiter so filaments stay sharp. Sources are smoke-rake nozzles at the inlet, a chimney, rotor tips, a dust layer, or heaters.
- **Render**: a near-black background with gray schlieren-style shading from the vorticity magnitude. Dye is screen-blended on top so it glows. Each project has a color: Ankilatro `#fe5f55`, Cloze Rephraser `#3fc8ff`, HowseHowld `#d9a441`, ScanAir `#a6f05a`. The activity tank uses a heat ramp.
- **Looping**: the flow is warmed up until the wake is fully developed, then recorded. The last second is crossfaded into the first so the animation loops seamlessly. The drone's position is periodic in the loop length, so it lines up across the seam.
- **Output**: animated AVIF at 20 fps (about a fifth the size of the same animation as WebP), plus a `-still.webp` frame that the README serves under `prefers-reduced-motion` and to browsers without AVIF. The activity graphic is a small animated WebP. Each graphic has a `-mobile` layout that the README selects below 600px.
- **Type**: Space Grotesk and JetBrains Mono (both SIL Open Font License, in `fonts/`).

## Graphics

- `hero.avif`: white smoke-wire streaklines, like a wind-tunnel photograph, run into the letters of my name and roll up into a turbulent wake. `HERO_STYLE` in `generate.py` switches to a single cold-blue smoke (`ice`).
- `projects/ankilatro.avif`: real Balatro cards (Jimbo, the ace of hearts, the king of spades) and chips shed vortex streets in Balatro's mult red and chips blue, under CRT scanlines. The card art comes from your own copy of the game and is not committed: extract `Balatro.exe` (it's a zip) and point `BALATRO_SRC` at the folder, which defaults to `~/Desktop/Balatro SRC/Balatro`.
- `projects/cloze.avif`: a "sentence" of word blocks with one cloze blank. The flow squeezes through the gaps and comes out reworded.
- `projects/howse.avif`: HowseHowld's own logo house (`src/howsehowld-logo.svg`) stands in cream and gold smoke and sheds a wake of vortices.
- `projects/scanair.avif`: a drone flies a terrain-following survey path. Its rotor downwash hits the ground and kicks up dust, and a camera footprint flashes at each waypoint.
- `activity.webp` (CI): each week of the contribution calendar is a heater on the floor of a convection tank, hotter for busier weeks. The day-by-day calendar sits underneath.

- `buttons/email.svg`, `buttons/linkedin.svg`: contact buttons with smoke streaklines drifting through them (CSS keyframes) and outlined Space Grotesk labels, from `buttons.py`.

## Regenerate

From the repository root:

```sh
python -m pip install -r assets/requirements.txt
python assets/generate.py                  # everything, desktop + mobile (~10 min)
python assets/generate.py hero --preview   # quick PNG frames of one graphic
python assets/buttons.py                   # the contact buttons
```

Commit the AVIFs and stills alongside the scripts. To change the hero's tagline and fields, edit `TAGLINE` and `FIELDS` at the top of `generate.py`.

The activity graphic is not committed. Every hour `.github/workflows/activity.yml` fetches the calendar. When the calendar has changed, it re-runs the simulation and publishes `activity*.webp` to the `output` branch. To draw it locally:

```sh
GITHUB_TOKEN=$(gh auth token) python assets/activity.py --out dist
```
