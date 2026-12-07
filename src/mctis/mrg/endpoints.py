"""Combine spatially confirmed AP arrivals at the two distal recording sites."""
from .five_beat_response import both_sites, classify_site


def classify_sides(sides, hz):
    if len(sides) != 2 or sides[0]["node"] == sides[1]["node"]:
        raise ValueError("Two distinct distal recording sites are required")
    details = []
    for side in sides:
        times = [s * 1000 for s in side["temporal"]["full_record_times_s"]]
        bursts = classify_site(times, hz)
        sensitivity = sorted({
            classify_site(times, hz, group_gap_ms=gap, quiet_fraction=quiet)["state"]
            for gap in (4, 5, 6) for quiet in (.2, .25, .3)
        })
        # Bins are baseline, five half-open stimulus cycles, and the post-offset window.
        counts = bursts["events_per_clock_bin"]
        reliable = bool(side["spatial_consistent"] and counts[0] == 0)
        details.append(dict(
            node=side["node"], times_ms=times, spatial=side["spatial_consistent"],
            counts=counts, stimulation_arrival=(sum(counts[1:6]) > 0 if reliable else None),
            full_record_arrival=(bool(times) if reliable else None),
            state=bursts["state"], sensitivity=sensitivity,
            group_starts_ms=bursts["group_starts_ms"], group_sizes=bursts["group_sizes"],
            allocation_outcomes=bursts["allocation_outcomes"], nominal_metrics=bursts["metrics"],
            majority_reference=(bursts["majority_reference"] if reliable else "REVIEW"),
        ))

    # A requires an arrival at each site during stimulation. N is satisfied by
    # one confirmed arrival at either site, including in the offset window.
    stimulation = [s["stimulation_arrival"] for s in details]
    first = False if False in stimulation else (None if None in stimulation else True)
    full_record = [s["full_record_arrival"] for s in details]
    arrival = True if True in full_record else (None if None in full_record else False)
    nominal = both_sites([s["state"] for s in details])
    stable = None not in full_record and all(len(s["sensitivity"]) == 1 for s in details)
    return dict(sites=details, first=first, arrival=arrival, nominal=nominal,
                five=nominal if stable else "REVIEW",
                five_majority_reference=both_sites([s["majority_reference"] for s in details]))
