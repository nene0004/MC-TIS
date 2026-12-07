from collections import Counter
from itertools import product
from math import cos, floor, hypot, isfinite, log, pi, sin, sqrt

EPS = 1e-8  # milliseconds

def group_events(arrivals, gap_ms):
    groups = []
    for t in arrivals:
        if groups and t - groups[-1][-1] <= gap_ms + EPS:
            groups[-1].append(t)
        else:
            groups.append([t])
    return groups

def cycle_index(t, onset, period):
    # 0 and 6 collect pre- and post-stimulation events, beats are 1 through 5.
    return max(0, min(6, floor((t - onset + EPS) / period) + 1))

def evaluate_map(groups, bin_counts, assignments, onset, period, min_quiet):
    indices = [i for i, beat in enumerate(assignments) if 1 <= beat <= 5]
    if [assignments[i] for i in indices] != [1, 2, 3, 4, 5]:
        return "missing_or_extra_group", None
    counts = [bin_counts[i][beat] for beat, i in enumerate(indices, start=1)]
    if min(counts) < 2:
        return "fewer_than_two_in_assigned_beat", None
    packets = [groups[i] for i in indices]
    starts = [g[0] for g in packets]
    late = starts[1:]
    intervals = [b-a for a,b in zip(late, late[1:])]
    angles = [2*pi*(v-onset)/period for v in late]
    resultant = hypot(sum(map(cos, angles)), sum(map(sin, angles))) / 4
    sd_ms = period/(2*pi)*sqrt(-2*log(max(1e-300, min(1, resultant))))
    silence = [b[0]-a[-1] for a,b in zip(packets[1:4], packets[2:])]
    metrics = dict(assigned_beat_spikes=counts, whole_group_spikes=[len(g) for g in packets],
                   onset_latency_ms=starts[0]-onset, first_to_second_ms=starts[1]-starts[0],
                   late_intervals_ms=intervals, late_phase_sd_ms=sd_ms, late_quiet_ms=silence)
    if any(d < .875*period-EPS or d > 1.125*period+EPS for d in intervals):
        return "late_interval", metrics
    if sd_ms > .125*period+EPS:
        return "late_phase_dispersion", metrics
    if min(silence) < min_quiet-EPS:
        return "late_quiet_gap", metrics
    return "qualifies", metrics

def classify_site(arrival_ms, beat_hz, *, onset_ms=10, group_gap_ms=5, quiet_fraction=.25):
    if beat_hz not in (10, 25, 50):
        raise ValueError("Protocol supports 10, 25, 50 Hz")
    times = list(arrival_ms)
    if not all(map(isfinite,times)) or any(a >= b for a,b in zip(times,times[1:])):
        raise ValueError("Supply unique, increasing, finite confirmed arrival times")
    if times and (times[0] < -EPS or times[-1] > onset_ms+5000/beat_hz+40+EPS):
        raise ValueError("Event outside the protocol recording window")
    period = 1000/beat_hz
    packets = group_events(times, group_gap_ms)
    histograms = [Counter(cycle_index(t,onset_ms,period) for t in packet) for packet in packets]
    options = []
    majority_bins = []
    for packet,histogram in zip(packets,histograms):
        start_bin = cycle_index(packet[0],onset_ms,period)
        modal = [b for b,n in histogram.items() if n==max(histogram.values())]
        options.append(sorted({start_bin,*modal}))
        majority_bins.append(modal[0] if 2*histogram[modal[0]] > len(packet) else None)
    outcomes = Counter()
    metrics = None
    majority_map = tuple(majority_bins)
    majority_reference = "REVIEW"
    for mapping in product(*options):
        reason,detail = evaluate_map(packets,histograms,mapping,onset_ms,period,quiet_fraction*period)
        outcomes[reason] += 1
        if mapping == majority_map:
            majority_reference = "PASS" if reason == "qualifies" else "FAIL"
        if detail is not None and (metrics is None or reason=="qualifies"):
            metrics = detail
    if times and times[0] < onset_ms-EPS:
        state = "REVIEW"
        majority_reference = "REVIEW"
    elif not outcomes["qualifies"]:
        state = "FAIL"
    elif len(outcomes)==1:
        state = "PASS"
    else:
        state = "REVIEW"
    return dict(state=state, majority_reference=majority_reference,
                allocation_outcomes=dict(outcomes), metrics=metrics,
                events_per_clock_bin=[sum(h[k] for h in histograms) for k in range(7)],
                group_starts_ms=[g[0] for g in packets], group_sizes=[len(g) for g in packets],
                assignment_options=options)

def both_sites(states):
    return "FAIL" if "FAIL" in states else ("REVIEW" if "REVIEW" in states else "PASS")
