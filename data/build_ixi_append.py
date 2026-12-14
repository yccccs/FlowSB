"""Build the paired IXI_APPEND PNG dataset from existing registered IXI volumes."""

import argparse
import csv
import hashlib
import json
import shutil
import tempfile
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import cv2
import nibabel as nib
import numpy as np
from scipy.ndimage import zoom


AXES = "xyz"
PHASES = ("train", "val", "test")
SIZE = 256
TRAIN_TARGETS = (28000, 38000, 34000)
MANIFEST_FIELDS = (
    "split", "file", "subject", "axis", "source_slice_index", "crop_z_start",
    "crop_z_stop_exclusive", "shared_area_fraction", "missing_t2_fraction", "sha256_t1", "sha256_t2",
)
MIN_AREA = 0.65
MAX_MISSING = 0.02
Z_END_TRIM = 0.15
ZERO_SIGNAL = 1e-6


@dataclass
class Subject:
    name: str
    fixed: Path
    registered: Path


@dataclass
class Scan:
    subject: Subject
    z_range: tuple
    candidates: tuple


@dataclass
class Slice:
    axis: int
    index: int
    shared_area: float
    missing_t2: float
    filename: str = ""


def paired_subjects(root, split):
    fixed = {
        path.name[:-len("-T1.nii.gz")]: path
        for path in (root / split / "T1").glob("*-T1.nii.gz")
    }
    registered = {
        path.name[:-len("-T2_reg.nii.gz")]: path
        for path in (root / split / "reg").glob("*-T2_reg.nii.gz")
    }
    return [Subject(key, fixed[key], registered[key]) for key in sorted(fixed.keys() & registered.keys())]


def load_pair(subject):
    fixed = nib.load(subject.fixed)
    registered = nib.load(subject.registered)
    if fixed.shape != registered.shape or len(fixed.shape) != 3:
        raise ValueError(f"Incompatible volume shapes for {subject.name}")
    if not np.allclose(fixed.affine, registered.affine, atol=1e-3, rtol=0):
        raise ValueError(f"Incompatible volume grids for {subject.name}")
    a = fixed.get_fdata(dtype=np.float32, caching="unchanged")
    b = registered.get_fdata(dtype=np.float32, caching="unchanged")
    if not np.isfinite(a).all() or not np.isfinite(b).all():
        raise ValueError(f"Nonfinite volume data for {subject.name}")
    return a, b, fixed.header.get_zooms()


def fraction(count, total):
    return np.divide(count, total, out=np.zeros(len(count), dtype=np.float64), where=total > 0)


def profile(foreground, shared, missing, axis):
    other_axes = tuple(index for index in range(3) if index != axis)
    head = foreground.sum(axis=other_axes, dtype=np.int32)
    shared_count = shared.sum(axis=other_axes, dtype=np.int32)
    missing_count = missing.sum(axis=other_axes, dtype=np.int32)
    return head, shared_count, fraction(missing_count, head)


def scan_subject(subject):
    a, b, _ = load_pair(subject)
    a_peak = np.percentile(a[::4, ::4, ::4], 99)
    b_peak = np.percentile(b[::4, ::4, ::4], 99)
    foreground = a > 0.10 * a_peak
    shared = foreground & (b > 0.10 * b_peak)
    missing = foreground & (b <= ZERO_SIGNAL)

    head, shared_z, missing_z = profile(foreground, shared, missing, 2)
    # Follow the contiguous area around the strongest axial slice. Keep thin
    # superior layers while T2 still covers the T1 foreground in those layers.
    usable = (head >= 0.03 * head.max()) & (missing_z <= MAX_MISSING)
    center = int(shared_z.argmax())
    if shared_z[center] == 0 or not usable[center]:
        raise ValueError(f"No common axial window around the center of {subject.name}")
    low = center
    high = center + 1
    while low > 0 and usable[low - 1]:
        low -= 1
    while high < len(usable) and usable[high]:
        high += 1

    cropped = [mask[:, :, low:high] for mask in (foreground, shared, missing)]
    candidates = []
    for axis in range(3):
        head, shared_count, missed = profile(*cropped, axis)
        area = fraction(shared_count, np.full(len(head), shared_count.max()))
        valid = (head > 0) & (area >= MIN_AREA) & (missed <= MAX_MISSING)
        if axis == 2:
            margin = int(np.ceil(Z_END_TRIM * len(valid)))
            if margin:
                valid[:margin] = False
                valid[-margin:] = False
        candidates.append([
            Slice(axis, int(index), float(area[index]), float(missed[index]))
            for index in np.flatnonzero(valid)
        ])
    return Scan(subject, (low, high), tuple(candidates))


def split_targets(subject_count, train_subject_count):
    quotients = [divmod(target * subject_count, train_subject_count) for target in TRAIN_TARGETS]
    targets = [count for count, _ in quotients]
    total = round(sum(TRAIN_TARGETS) * subject_count / train_subject_count)
    by_remainder = sorted(range(3), key=lambda axis: -quotients[axis][1])
    for axis in by_remainder[:total - sum(targets)]:
        targets[axis] += 1
    return targets


def choose_slices(scans, targets):
    output = {scan.subject.name: [] for scan in scans}
    for axis, target in enumerate(targets):
        candidates = [scan.candidates[axis] for scan in scans]
        sizes = [len(group) for group in candidates]
        available = sum(sizes)
        print(f"{AXES[axis]}: {available:,} eligible pairs, selecting {target:,}", flush=True)
        if available < target or min(sizes) == 0:
            raise ValueError(f"{AXES[axis]} does not meet the target or lacks subjects")

        ceiling = next(n for n in range(1, max(sizes) + 1) if sum(min(n, s) for s in sizes) >= target)
        quotas = [min(ceiling - 1, size) for size in sizes]
        candidates_for_extra = [i for i, size in enumerate(sizes) if size >= ceiling]
        candidates_for_extra.sort(key=lambda i: (-sizes[i], scans[i].subject.name))
        for i in candidates_for_extra[:target - sum(quotas)]:
            quotas[i] += 1

        for scan, group, keep in zip(scans, candidates, quotas):
            # Take the best-covered slice in each interval to retain depth coverage.
            for interval in np.array_split(np.arange(len(group)), keep):
                best = max(
                    (group[i] for i in interval),
                    key=lambda sample: (sample.shared_area * (1 - sample.missing_t2), -sample.index),
                )
                output[scan.subject.name].append(best)

    number = 0
    for samples in output.values():
        for sample in samples:
            sample.filename = f"{number:06d}.png"
            number += 1
    if number != sum(targets):
        raise ValueError(f"Selected {number} unexpected pairs")
    return output


def normalize_png_pixels(image):
    extent = image.max() - image.min()
    if extent < 1e-5:
        raise ValueError("Cannot export a constant slice")
    scaled = (image - image.min()) / extent
    return (np.clip(scaled, 0, 1) * 255).astype(np.uint8)


def render_slice(volume, spacing, axis, index):
    indices = [slice(None)] * 3
    indices[axis] = index
    # Basic indexing yields a view even when the NIfTI volume is Fortran ordered.
    pixels = volume[tuple(indices)]
    if axis == 2:
        # Match the legacy axial PNG orientation and resize.
        return normalize_png_pixels(zoom(pixels, (SIZE / pixels.shape[0], SIZE / pixels.shape[1]),
                                         order=1, mode="nearest"))

    # Keep superior at the top and preserve the physical aspect ratio in X/Y views.
    pixels = pixels.T[::-1]
    horizontal_axis = 1 - axis
    width_mm = pixels.shape[1] * spacing[horizontal_axis]
    height_mm = pixels.shape[0] * spacing[2]
    scale = SIZE / max(width_mm, height_mm)
    width, height = round(width_mm * scale), round(height_mm * scale)
    resampled = cv2.resize(np.ascontiguousarray(pixels), (width, height), interpolation=cv2.INTER_LINEAR)
    background = np.zeros((SIZE, SIZE), dtype=np.uint8)
    top, left = (SIZE - height) // 2, (SIZE - width) // 2
    background[top:top + height, left:left + width] = normalize_png_pixels(resampled)
    return background


def write_png(path, pixels):
    ok, encoded = cv2.imencode(".png", pixels, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise OSError(f"Cannot encode {path}")
    data = encoded.tobytes()
    path.write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def export_subject(stage, phase, scan, samples):
    a, b, spacing = load_pair(scan.subject)
    low, high = scan.z_range
    volumes = (a[:, :, low:high], b[:, :, low:high])
    rows = []
    for sample in samples:
        hashes = []
        for domain, volume in zip("AB", volumes):
            image = render_slice(volume, spacing, sample.axis, sample.index)
            hashes.append(write_png(stage / f"{phase}{domain}" / sample.filename, image))
        source_index = sample.index + low if sample.axis == 2 else sample.index
        rows.append((
            phase, sample.filename, scan.subject.name, AXES[sample.axis], source_index, low, high,
            f"{sample.shared_area:.8f}", f"{sample.missing_t2:.8f}", *hashes,
        ))
    return rows


def verify_dataset(stage, rows, phase_counts, retained_training=None):
    expected_names = {phase: set() for phase in phase_counts}
    people = {phase: set() for phase in phase_counts}
    hashes_by_phase = {key: {} for key in "AB"}
    for phase, filename, subject, *_metadata, hash_a, hash_b in rows:
        if filename in expected_names[phase]:
            raise ValueError(f"Repeated manifest filename {phase}/{filename}")
        expected_names[phase].add(filename)
        people[phase].add(subject)
        for domain, expected in zip("AB", (hash_a, hash_b)):
            previous = hashes_by_phase[domain].setdefault(expected, phase)
            if previous != phase:
                raise ValueError(f"Duplicate PNG across {previous} and {phase}: {filename}")
            if phase == "train" and retained_training is not None:
                continue
            path = stage / f"{phase}{domain}" / filename
            data = path.read_bytes()
            if hashlib.sha256(data).hexdigest() != expected:
                raise ValueError(f"PNG checksum mismatch for {path}")
            if not data.startswith(b"\x89PNG\r\n\x1a\n"):
                raise ValueError(f"Invalid PNG signature for {path}")
            array = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            if array is None or array.shape != (SIZE, SIZE) or array.dtype != np.uint8:
                raise ValueError(f"Invalid PNG image data for {path}")
            if array.min() == array.max():
                raise ValueError(f"Uniform PNG image for {path}")

    for phase, count in phase_counts.items():
        if len(expected_names[phase]) != count:
            raise ValueError(f"Invalid image count for {phase}")
        root = retained_training if phase == "train" and retained_training is not None else stage
        for domain in "AB":
            actual_names = {path.name for path in (root / f"{phase}{domain}").iterdir()}
            if actual_names != expected_names[phase]:
                raise ValueError(f"Unexpected files in {phase}{domain}")
    if people["train"] & (people["val"] | people["test"]) or people["val"] & people["test"]:
        raise ValueError("A subject appears in more than one split")
    return {phase: len(group) for phase, group in people.items()}


def retained_rows(output, training_subjects):
    with (output / "manifest.csv").open(encoding="utf-8", newline="") as file:
        reader = csv.DictReader(file)
        if tuple(reader.fieldnames or ()) != MANIFEST_FIELDS:
            raise ValueError("The existing training manifest has an unexpected format")
        rows = [tuple(row[field] for field in MANIFEST_FIELDS) for row in reader if row["split"] == "train"]
    if {row[2] for row in rows} != training_subjects:
        raise ValueError("The existing training subjects differ from the registered training split")
    if Counter(row[3] for row in rows) != dict(zip(AXES, TRAIN_TARGETS)):
        raise ValueError("The existing training manifest has unexpected axis counts")
    return rows


def publish_evaluation(stage, output):
    backup = stage / "previous"
    backup.mkdir()
    names = [f"{phase}{domain}" for phase in ("val", "test") for domain in "AB"]
    names.extend(("manifest.csv", "build_summary.json"))
    saved, installed = [], []
    try:
        for name in names:
            (output / name).rename(backup / name)
            saved.append(name)
            (stage / name).rename(output / name)
            installed.append(name)
    except BaseException:
        for name in reversed(installed):
            (output / name).rename(stage / name)
        for name in reversed(saved):
            (backup / name).rename(output / name)
        raise
    if stage.resolve().parent != output.parent:
        raise ValueError(f"Unexpected staging directory {stage}")
    shutil.rmtree(stage)


def build(registered, output, workers, expand_evaluation=False):
    if output.exists() and not expand_evaluation:
        raise FileExistsError(output)
    subjects = {name: paired_subjects(registered, name) for name in PHASES}
    patient_sets = {split: {subject.name for subject in group} for split, group in subjects.items()}
    if patient_sets["train"] & (patient_sets["val"] | patient_sets["test"]) or patient_sets["val"] & patient_sets["test"]:
        raise ValueError("The registered source repeats a subject across splits")
    if any(not group for group in subjects.values()):
        raise ValueError("A registered split is empty")

    counts = {phase: sum(split_targets(len(group), len(subjects["train"]))) for phase, group in subjects.items()}
    phases = PHASES[1:] if expand_evaluation else PHASES
    rows, eligible = [], {}
    if expand_evaluation:
        rows = retained_rows(output, patient_sets["train"])
        existing_summary = json.loads((output / "build_summary.json").read_text(encoding="utf-8"))
        eligible["train"] = existing_summary["eligible_pairs_by_axis"]
        print(f"Verified that the {len(patient_sets['train'])} retained training subjects are disjoint from val and test", flush=True)

    stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
    print(f"Staging dataset at {stage}", flush=True)

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for phase in phases:
            scans = []
            for scan in pool.map(scan_subject, subjects[phase]):
                scans.append(scan)
                if len(scans) % 50 == 0 or len(scans) == len(subjects[phase]):
                    print(f"Screened {phase} {len(scans)}/{len(subjects[phase])} subjects", flush=True)
            eligible[phase] = {
                AXES[axis]: sum(len(scan.candidates[axis]) for scan in scans) for axis in range(3)
            }
            choices = choose_slices(scans, split_targets(len(scans), len(subjects["train"])))
            for domain in "AB":
                (stage / f"{phase}{domain}").mkdir()
            exported = 0
            for scan_rows in pool.map(
                lambda scan: export_subject(stage, phase, scan, choices[scan.subject.name]), scans
            ):
                rows.extend(scan_rows)
                exported += len(scan_rows)
                if exported // 10000 > (exported - len(scan_rows)) // 10000 or exported == counts[phase]:
                    print(f"Exported {exported:,} {phase} pairs", flush=True)

    with (stage / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(MANIFEST_FIELDS)
        writer.writerows(rows)
    print(f"Verifying {2 * sum(counts[phase] for phase in phases):,} new PNGs and split provenance", flush=True)
    patient_counts = verify_dataset(stage, rows, counts, output if expand_evaluation else None)
    if patient_counts != {phase: len(group) for phase, group in subjects.items()}:
        raise ValueError("The export did not cover all source subjects")
    axes_by_phase = {phase: dict(Counter(row[3] for row in rows if row[0] == phase)) for phase in PHASES}
    summary = {
        "pairs": counts,
        "subjects": patient_counts,
        "train_pairs_by_axis": axes_by_phase["train"],
        "pairs_by_split_and_axis": axes_by_phase,
        "eligible_pairs_by_axis": eligible["train"],
        "eligible_pairs_by_split_and_axis": eligible,
        "max_t2_zero_fraction": MAX_MISSING,
        "min_shared_area_fraction_of_peak": MIN_AREA,
        "extra_axial_trim_per_end": Z_END_TRIM,
        "patient_splits_disjoint": True,
        "source_registered": str(registered.resolve()),
        "png_shape": [SIZE, SIZE],
        "png_dtype": "uint8 grayscale",
    }
    (stage / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    if expand_evaluation:
        publish_evaluation(stage, output)
    else:
        stage.rename(output)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registered-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--expand-evaluation", action="store_true", help="Retain existing training PNGs")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    output = args.output.resolve()
    lock = output.with_name(f".{output.name}.lock")
    lock.open("x").close()
    try:
        build(args.registered_root, output, args.workers, args.expand_evaluation)
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
