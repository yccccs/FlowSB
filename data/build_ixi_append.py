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
SIZE = 256
TRAIN_TARGETS = (28000, 38000, 34000)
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


def choose_slices(scans):
    output = {scan.subject.name: [] for scan in scans}
    for axis, target in enumerate(TRAIN_TARGETS):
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
    if number != sum(TRAIN_TARGETS):
        raise ValueError(f"Selected {number} unexpected training pairs")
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


def export_subject(stage, scan, samples):
    a, b, spacing = load_pair(scan.subject)
    low, high = scan.z_range
    volumes = (a[:, :, low:high], b[:, :, low:high])
    rows = []
    for sample in samples:
        hashes = []
        for directory, volume in zip(("trainA", "trainB"), volumes):
            image = render_slice(volume, spacing, sample.axis, sample.index)
            hashes.append(write_png(stage / directory / sample.filename, image))
        source_index = sample.index + low if sample.axis == 2 else sample.index
        rows.append((
            "train", sample.filename, scan.subject.name, AXES[sample.axis], source_index, low, high,
            f"{sample.shared_area:.8f}", f"{sample.missing_t2:.8f}", *hashes,
        ))
    return rows


def checked_evaluation_rows(stage, evaluation, phase, subjects):
    directories = [evaluation / f"{phase}{domain}" for domain in "AB"]
    names = [sorted(path.name for path in directory.glob("*.png")) for directory in directories]
    if names[0] != names[1] or not names[0]:
        raise ValueError(f"Invalid legacy evaluation filenames for {phase}")
    current = None
    for filename in names[0]:
        subject_index, offset = divmod(int(Path(filename).stem), 25)
        subject = subjects[subject_index]
        index = 128 + offset
        if current != subject.name:
            a, b, spacing = load_pair(subject)
            current = subject.name

        hashes = []
        for directory, volume in zip(directories, (a, b)):
            old_png = directory / filename
            data = old_png.read_bytes()
            actual = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_UNCHANGED)
            expected = render_slice(volume, spacing, 2, index)
            if not np.array_equal(actual, expected):
                raise ValueError(f"Cannot trace legacy image {old_png} to {subject.name} z={index}")
            shutil.copyfile(old_png, stage / directory.name / filename)
            hashes.append(hashlib.sha256(data).hexdigest())
        yield (phase, filename, subject.name, "z", index, "", "", "", "", *hashes)


def verify_dataset(stage, rows, phase_counts):
    expected_names = {phase: set() for phase in phase_counts}
    people = {phase: set() for phase in phase_counts}
    hashes_by_phase = {key: {} for key in "AB"}
    for phase, filename, subject, *_metadata, hash_a, hash_b in rows:
        if filename in expected_names[phase]:
            raise ValueError(f"Repeated manifest filename {phase}/{filename}")
        expected_names[phase].add(filename)
        people[phase].add(subject)
        for domain, expected in zip("AB", (hash_a, hash_b)):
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
            previous = hashes_by_phase[domain].setdefault(expected, phase)
            if previous != phase:
                raise ValueError(f"Duplicate PNG across {previous} and {phase}: {path}")

    for phase, count in phase_counts.items():
        if len(expected_names[phase]) != count:
            raise ValueError(f"Invalid image count for {phase}")
        for domain in "AB":
            actual_names = {path.name for path in (stage / f"{phase}{domain}").iterdir()}
            if actual_names != expected_names[phase]:
                raise ValueError(f"Unexpected files in {phase}{domain}")
    if people["train"] & (people["val"] | people["test"]) or people["val"] & people["test"]:
        raise ValueError("A subject appears in more than one split")
    return {phase: len(group) for phase, group in people.items()}


def build(registered, evaluation, output, workers):
    output = output.resolve()
    if output.exists():
        raise FileExistsError(output)
    subjects = {name: paired_subjects(registered, name) for name in ("train", "val", "test")}
    patient_sets = {split: {subject.name for subject in group} for split, group in subjects.items()}
    if patient_sets["train"] & (patient_sets["val"] | patient_sets["test"]) or patient_sets["val"] & patient_sets["test"]:
        raise ValueError("The registered source repeats a subject across splits")

    cv2.setNumThreads(1)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        scans = []
        for scan in pool.map(scan_subject, subjects["train"]):
            scans.append(scan)
            if len(scans) % 50 == 0:
                print(f"Screened {len(scans)}/{len(subjects['train'])} subjects", flush=True)
        choices = choose_slices(scans)
        stage = Path(tempfile.mkdtemp(prefix=f".{output.name}.building-", dir=output.parent))
        print(f"Staging dataset at {stage}", flush=True)
        for split in subjects:
            for domain in "AB":
                (stage / f"{split}{domain}").mkdir()
        rows = []
        for scan_rows in pool.map(
            lambda scan: export_subject(stage, scan, choices[scan.subject.name]), scans
        ):
            rows.extend(scan_rows)
            if len(rows) // 10000 > (len(rows) - len(scan_rows)) // 10000:
                print(f"Exported {len(rows):,} training pairs", flush=True)

    counts = {"train": sum(TRAIN_TARGETS)}
    for phase in ("val", "test"):
        evaluation_rows = list(checked_evaluation_rows(stage, evaluation, phase, subjects[phase]))
        rows.extend(evaluation_rows)
        counts[phase] = len(evaluation_rows)

    fields = ("split", "file", "subject", "axis", "source_slice_index",
              "crop_z_start", "crop_z_stop_exclusive", "shared_area_fraction", "missing_t2_fraction",
              "sha256_t1", "sha256_t2")
    with (stage / "manifest.csv").open("w", encoding="utf-8", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(fields)
        writer.writerows(rows)
    print(f"Verifying all {2 * len(rows):,} PNGs", flush=True)
    patient_counts = verify_dataset(stage, rows, counts)
    summary = {
        "pairs": counts,
        "subjects": patient_counts,
        "train_pairs_by_axis": dict(Counter(row[3] for row in rows if row[0] == "train")),
        "eligible_pairs_by_axis": {
            AXES[axis]: sum(len(scan.candidates[axis]) for scan in scans) for axis in range(3)
        },
        "max_t2_zero_fraction": MAX_MISSING,
        "min_shared_area_fraction_of_peak": MIN_AREA,
        "extra_axial_trim_per_end": Z_END_TRIM,
        "eval_pngs_pixel_checked_against_registered_source": True,
        "source_registered": str(registered.resolve()),
        "evaluation_png_source": str(evaluation.resolve()),
        "png_shape": [SIZE, SIZE],
        "png_dtype": "uint8 grayscale",
    }
    (stage / "build_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    stage.rename(output)
    print(json.dumps(summary, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--registered-root", type=Path, required=True)
    parser.add_argument("--evaluation-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()
    build(args.registered_root, args.evaluation_root, args.output, args.workers)


if __name__ == "__main__":
    main()
