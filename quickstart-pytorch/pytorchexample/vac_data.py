"""Map VAC calcium-imaging sessions onto Flower clients.

One mouse = one Flower client. Each client only ever sees its own mouse's
extinction sessions (E1/E2/E3); a few mice are held out entirely so the
server can test the shared model on animals no client trained on.
"""

import csv
from collections import Counter
from dataclasses import dataclass
from fractions import Fraction
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

# Default: final_proj/Data, found relative to this file. This works when you
# run/import vac_data.py from the repo, but NOT under `flwr run`: Flower
# installs a copy of the app in ~/.flwr/apps/..., where this relative path
# points nowhere. Flower apps call set_data_dir() with the `data-dir` value
# from pyproject.toml instead.
DATA_DIR = Path(__file__).resolve().parents[2] / "Data"
MANIFEST = DATA_DIR / "manifest.csv"


def set_data_dir(path) -> None:
    """Point every loader in this module at `path` (the folder with manifest.csv)."""
    global DATA_DIR, MANIFEST
    new = Path(path).expanduser().resolve()
    if new != DATA_DIR:
        DATA_DIR, MANIFEST = new, new / "manifest.csv"
        load_sessions.cache_clear()  # sessions cached from the old folder are stale

DAYS = ("E1", "E2", "E3")                      # the classes we predict
LABEL = {day: i for i, day in enumerate(DAYS)}  # E1 -> 0, E2 -> 1, E3 -> 2

# Mice kept out of federated training; the server evaluates on them.
# Change this to try a different split.
HELD_OUT = ("M35", "M36", "M37")


@dataclass(frozen=True)
class Session:
    """One recording session and where its two files live."""

    animal: str       # e.g. "M21"
    day: str          # "E1", "E2" or "E3"
    context: str      # "SC" or "MC"
    traces: Path      # neurons x time trace CSV
    timestamps: Path  # tone/shock event CSV

    @property
    def label(self) -> int:
        return LABEL[self.day]


@lru_cache(maxsize=1)
def load_sessions() -> tuple[Session, ...]:
    """Read the manifest once and return every extinction session."""
    with open(MANIFEST, newline="", encoding="utf-8-sig") as f:
        reader = csv.reader(f)
        next(reader)            # banner row ("Convert Cell Set To CSV And TIFF")
        header = next(reader)   # the real column names
        rows = [dict(zip(header, r)) for r in reader if any(r)]

    sessions = []
    for row in rows:
        if row["Session"] not in DAYS:
            continue  # skip PRE, FC and TT: they aren't extinction days
        animal = row["Animal"].strip()
        folder = DATA_DIR / animal
        sessions.append(
            Session(
                animal=animal,
                day=row["Session"],
                context=row["Group"],
                traces=folder / row["Cell Traces"].strip(),
                timestamps=folder / row["Timestamp CSVs"].strip(),
            )
        )
    return tuple(sessions)


# ---------------------------------------------------------------------------
# Cutting each session into per-tone windows
# ---------------------------------------------------------------------------

FPS = 10        # frame rate every session is brought to (frames/s)
PRE_S = 5       # baseline before the tone starts
DURING_S = 30   # the tone itself (tones last 29.95-30.00 s)
POST_S = 5      # after the tone ends (extinction sessions have no shock)

# The same in samples: 50, 300 and 50.
PRE, DURING, POST = PRE_S * FPS, DURING_S * FPS, POST_S * FPS
WINDOW = PRE + DURING + POST  # 400 samples per trial

# Time of each sample relative to tone onset: -5.0, -4.9, ..., 34.9 s.
# Not used for cutting; handy as the x-axis when plotting a window.
# Samples [0, 50) are PRE, [50, 350) are DURING and [350, 400) are POST.
# The shortest silence between tones is 10 s, so POST of one trial and PRE
# of the next touch but never overlap.
OFFSETS = np.arange(-PRE, DURING + POST) / FPS

# print("OFFSETS: ", OFFSETS)


def read_traces(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """Return (times, traces): times is (T,), traces is (T, n_cells)."""
    # The first two rows are cell names and "accepted" status, not numbers.
    data = np.loadtxt(path, delimiter=",", skiprows=2)
    times = data[:, 0]
    traces = data[:, 1:]
    return times, traces




def resample_to_fps(
    times: np.ndarray, traces: np.ndarray, target_fps: int = FPS
) -> tuple[np.ndarray, np.ndarray]:
    """Bring a session to `target_fps` if it was recorded at another rate.

    Most sessions are already 10 fps and come back unchanged. The two
    15 fps sessions (M16 E2) are downsampled 15 -> 10 Hz, a 2:3 ratio.
    """
    fps = 1 / np.median(np.diff(times))
    if abs(fps - target_fps) < 0.5:
        return times, traces

    # Express the rate change as a small fraction: 10/15 -> up=2, down=3.
    ratio = Fraction(target_fps / fps).limit_denominator(20)
    up, down = ratio.numerator, ratio.denominator

    # resample_poly upsamples by `up`, low-pass filters (so fast wiggles the
    # new rate can't represent don't fold back in as fake slow ones, called
    # aliasing), then keeps every `down`-th sample. padtype="line" avoids
    # artefacts at the very start/end of the recording.
    new_traces = resample_poly(traces, up, down, axis=0, padtype="line")

    # Rebuild the time axis: same start time, new spacing between frames.
    new_fps = fps * up / down
    new_times = times[0] + np.arange(len(new_traces)) / new_fps
    return new_times, new_traces

def check_frame_rates(data_dir: Path | None = None) -> dict[str, float]:
    """Print the frame rate of every trace file under data_dir; return {file: fps}.

    Uses the median gap between frames (as resample_to_fps does), so a single
    dropped frame can't skew the estimate the way it would skew a mean.
    """
    data_dir = data_dir or DATA_DIR  # read at call time, so set_data_dir() applies
    rates = {}
    for path in sorted(data_dir.glob("*/*_traces.csv")):
        # Only the time column is needed, so skip loading the cell traces.
        times = np.loadtxt(path, delimiter=",", skiprows=2, usecols=0)
        rates[f"{path.parent.name}/{path.name}"] = 1 / np.median(np.diff(times))

    # I care about this: 

    print(rates)

    keys = np.array(list(rates.keys()))
    values = np.array(list(rates.values()))

    # Create a boolean mask for the range [11, inf)
    mask = (values >= 11)

    matching_keys = keys[mask]
    print("Matching Keys: ", matching_keys)

    # this part is pretty useless, it just gives a statistics summary

    by_rate = Counter(round(fps) for fps in rates.values())
    summary = ", ".join(f"{n} at ~{r} Hz" for r, n in sorted(by_rate.items()))
    print(f"{len(rates)} trace files: {summary}")
    for name, fps in rates.items():
        if abs(fps - FPS) >= 0.5:
            print(f"  {fps:6.2f} Hz  {name}")
    return rates


def tone_onsets(path: Path) -> list[tuple[float, str]]:
    """Every tone onset as (time_s, tone_type), e.g. (304.51, "CS_SC")."""
    onsets = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            time, label = line.strip().split(",")
            if label.startswith("CS") and label.endswith("_on"):
                onsets.append((float(time), label.removesuffix("_on")))
    return onsets

# print(tone_onsets(TEST_ONSETS))

def load_trials(session: Session) -> tuple[np.ndarray, list[str]]:
    """Cut one session into tone-locked windows.

    Returns
      windows:    (n_trials, n_cells, WINDOW) array, z-scored per cell
      tone_types: tone name for each trial ("CS_SC", "CS_MC" or "CS_m")
    """
    times, traces = read_traces(session.traces)
    times, traces = resample_to_fps(times, traces)  # no-op for 10 fps sessions

    # z-score each cell over the whole session so every cell is on the same
    # scale (std of 1). A flat cell (std 0) would divide by zero, so use 1.
    std = traces.std(axis=0)
    traces = (traces - traces.mean(axis=0)) / np.where(std > 0, std, 1)

    windows, tone_types = [], []
    for onset, tone in tone_onsets(session.timestamps):
        i = np.argmin(np.abs(times - onset))  # frame nearest the tone onset
        start, end = i - PRE, i + DURING + POST
        if start < 0 or end > len(times):
            continue  # window runs off the recording (e.g. a truncated session)
        windows.append(traces[start:end].T)  # (n_cells, 400), real frames
        tone_types.append(tone)
    return np.stack(windows), tone_types



def client_animals() -> list[str]:
    """Training mice in a fixed (sorted) order, so partition_id k always means the same mouse."""
    return sorted({s.animal for s in load_sessions()} - set(HELD_OUT))



def sessions_for_partition(partition_id: int, num_partitions: int) -> list[Session]:
    """The sessions belonging to Flower client `partition_id`."""
    animals = client_animals()
    if num_partitions != len(animals):
        raise ValueError(
            f"Simulation has {num_partitions} clients but there are "
            f"{len(animals)} training mice; set num-supernodes to {len(animals)}."
        )
    animal = animals[partition_id]
    return [s for s in load_sessions() if s.animal == animal]



def held_out_sessions() -> list[Session]:
    """Sessions from the held-out mice, for the server's evaluation."""
    return [s for s in load_sessions() if s.animal in HELD_OUT]


# Sanity checks: run only with `python vac_data.py`, never on import.
# (Flower imports this module in every client, so top-level code here would
# re-read these files every time a client starts.)
if __name__ == "__main__":
    TEST_TRACES = DATA_DIR / "M15" / "M15_2025-12-04-16-14-54_video-PP-BP-MC-CNMFE_RN-cellset_registered.6_traces.csv"
    TEST_ONSETS = DATA_DIR / "M15" / "csv4.csv"
    TEST_TRACES_15_HZ = DATA_DIR / "M16" / "M16_2025-12-15-15-41-09_video-PP-BP-MC-CNMFE_RN-cellset_registered.3_traces.csv"

    trace_test = read_traces(TEST_TRACES)
    trace_test_15_hz = read_traces(TEST_TRACES_15_HZ)

    print("10Hz: ", 1/np.mean(np.diff(trace_test[0])))
    print("15Hz: ", 1/np.mean(np.diff(trace_test_15_hz[0])))

    check_frame_rates()