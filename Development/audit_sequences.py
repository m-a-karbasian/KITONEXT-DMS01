"""Audit observed labels and internal frame gaps in the official daytime subset."""

import csv
from collections import defaultdict

from prepare_data import OUT, ROOT, read_sequences


def write_csv(path, columns, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns.split())
        writer.writerows(rows)


def audit():
    output = ROOT / "Testing & Results" / "Stage_1"
    sequences = read_sequences()
    index = defaultdict(list)
    with (OUT / "frame_index.csv").open(newline="") as src:
        for row in csv.DictReader(src):
            index[int(row["sequence_id"])].append(
                (row["driver_id"], int(row["frame"]), int(row["label"]), int(row["gap_before"]))
            )
    summary, gaps, runs = [], [], []
    for sid, ((driver, recording), data) in enumerate(sorted(sequences.items()), 1):
        frames = sorted(data)
        changes = across = both = missing = 0
        spans = []
        for i, f in enumerate(frames):
            label = data[f][1]
            gap = f - frames[i - 1] - 1 if i else 0
            assert index[sid][i] == (driver, f, label, gap)
            if i:
                old = data[frames[i - 1]][1]
                if gap:
                    gaps.append((sid, driver, recording, frames[i - 1]+1, f-1, gap, old, label))
                    missing += gap
                    both += int(old == label == 1)
                    across += int(old != label)
                else:
                    changes += int(old != label)
            if label == 1:
                if spans and spans[-1][1] == f-1:
                    spans[-1][1] = f
                else:
                    spans.append([f, f])
        assert len(index[sid]) == len(frames)
        lengths = [end-start+1 for start, end in spans]
        for (start,end), length in zip(spans,lengths):
            runs.append((sid,driver,recording,start,end,length,round(length/30,3)))
        longest = max(lengths, default=0)
        start,end = spans[lengths.index(longest)] if longest else ("","")
        positive = sum(lengths)
        summary.append((sid,driver,recording,len(frames),frames[0],frames[-1],data[frames[0]][1],
                        positive,len(frames)-positive,changes,across,len(spans),start,end,longest,
                        round(longest/30,3),sum(1 for g in gaps if g[0]==sid),missing,both))
    assert len(sequences) == len(index)
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output / "sequence_audit.csv", "sequence_id driver_id recording observed first_frame last_frame first_label drowsy awake adjacent_label_changes different_labels_across_gap drowsy_runs longest_start longest_end longest_frames longest_nominal_s gap_count missing_frames gaps_flanked_by_drowsy", summary)
    write_csv(output / "gap_locations.csv", "sequence_id driver_id recording first_missing last_missing missing_frames label_before label_after", gaps)
    write_csv(output / "drowsy_runs.csv", "sequence_id driver_id recording start_frame end_frame observed_frames nominal_seconds", runs)


if __name__ == "__main__":
    audit()
