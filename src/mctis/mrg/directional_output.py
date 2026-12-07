import numpy as np
VERSION = "directional_output_v1.0"

def directional_output_events(nodes, a, edges, component_ids, components,
                              checkpoint, pos, min_links=10, dt=2.5e-6):
    """Return each checkpoint peak once when a directional path is long enough.

    Legacy branch fields describe the sole qualified direction, when unique.
    They are null/empty for two qualified directions: use ``incoming_branches``.
    ``upstream_links`` is the maximum directional depth, not a chosen path.
    A collision is a possibility recorded as evidence, not a mechanism claim.
    """
    nodes = np.asarray(nodes)
    a = np.asarray(a)
    pos = np.asarray(pos)
    edges = np.asarray(edges, dtype=int).reshape(-1, 2)
    component_ids = np.asarray(component_ids)
    if len(a) != len(nodes) or len(component_ids) != len(nodes):
        raise ValueError("Candidate, node, and component lengths differ")
    if min_links < 1 or dt <= 0:
        raise ValueError("Positive min_links and dt are required")
    if not 0 <= checkpoint < len(pos):
        raise ValueError("Checkpoint is outside the recorded nodes")
    if len(pos) > 1 and not np.all(np.diff(pos) > 0):
        raise ValueError("Positions must increase strictly with node index")
    if len(nodes) and (np.any(nodes < 0) or np.any(nodes >= len(pos))):
        raise ValueError("Candidate node is outside positions")
    if len(edges):
        if np.any(edges < 0) or np.any(edges >= len(nodes)):
            raise ValueError("Edge references an absent candidate")
        if np.any(np.abs(nodes[edges[:, 1]] - nodes[edges[:, 0]]) != 1):
            raise ValueError("Every edge must join adjacent nodes")
        if np.any(a[edges[:, 1], 0] <= a[edges[:, 0], 0]):
            raise ValueError("Every edge must increase native peak time")
        if len(np.unique(edges, axis=0)) != len(edges):
            raise ValueError("Duplicate edges are invalid")
    event_keys = np.column_stack((nodes, a[:, 0]))
    if len(np.unique(event_keys, axis=0)) != len(nodes):
        raise ValueError("Duplicate native node/sample candidates are invalid")

    # Each array stores only its own spatial direction. Therefore a chain can
    # never turn back or concatenate the two inputs of an apparent collision.
    order = np.argsort(a[:, 0], kind="stable")
    states = {}
    for direction in (1, -1):
        predecessors = [[] for _ in range(len(nodes))]
        for i, j in edges:
            if nodes[j] - nodes[i] == direction:
                predecessors[j].append(int(i))
        depth = np.zeros(len(nodes), dtype=int)
        previous = np.full(len(nodes), -1, dtype=int)
        for j in order:
            if len(predecessors[j]) == 1:
                i = predecessors[j][0]
                previous[j] = i
                depth[j] = depth[i] + 1
        states[direction] = (predecessors, depth, previous)

    def branch_for(j, direction):
        predecessors, depth, previous = states[direction]
        ids = [int(j)]
        while previous[ids[-1]] >= 0:
            ids.append(int(previous[ids[-1]]))
        ids.reverse()
        ns = nodes[ids]
        samples = a[ids, 0].astype(int)
        times = samples * dt
        speeds = np.abs(np.diff(pos[ns])) / np.diff(times)
        assert np.all(np.diff(ns) == direction)
        return dict(direction="increasing_s" if direction == 1 else "decreasing_s",
                    upstream_links=int(depth[j]),
                    observed_branch_start_node=int(ns[0]),
                    observed_branch_start_s=float(times[0]),
                    branch_span_mm=float(abs(pos[ns[-1]] - pos[ns[0]]) * 1000),
                    local_velocity_mps_quantiles=np.quantile(speeds, [0, .1, .5, .9, 1]).tolist(),
                    node_indices=ns.astype(int).tolist(), peak_indices=samples.tolist(),
                    start_has_ambiguous_same_direction_predecessors=len(predecessors[ids[0]]) > 1,
                    path_has_two_sided_incoming_links=any(
                        len(states[1][0][k]) > 0 and len(states[-1][0][k]) > 0 for k in ids))

    result = []
    for j in np.flatnonzero(nodes == checkpoint):
        branches = [branch_for(j, d) for d in (1, -1)
                    if states[d][1][j] >= min_links]
        if not branches:
            continue
        qualified_dual = len(branches) == 2
        pred_counts = {"increasing_s" if d == 1 else "decreasing_s":
                       len(states[d][0][j]) for d in (1, -1)}
        two_sided_input = all(v > 0 for v in pred_counts.values())
        any_path_collision = any(b["path_has_two_sided_incoming_links"] for b in branches)
        any_start_ambiguity = any(b["start_has_ambiguous_same_direction_predecessors"] for b in branches)
        comp = components[int(component_ids[j])]
        unique = branches[0] if not qualified_dual else None
        result.append(dict(
            node=int(checkpoint), index=int(a[j, 0]), arrival_s=float(a[j, 0] * dt),
            peak_mV=float(a[j, 1] * 1000), amplitude_mV=float(a[j, 2] * 1000),
            prominence_mV=float(a[j, 3] * 1000),
            upstream_links=max(b["upstream_links"] for b in branches),
            upstream_links_semantics="maximum monotonic directional support; no path selected by maximum",
            observed_branch_start_node=unique["observed_branch_start_node"] if unique else None,
            observed_branch_start_s=unique["observed_branch_start_s"] if unique else None,
            branch_span_mm=unique["branch_span_mm"] if unique else None,
            local_velocity_mps_quantiles=unique["local_velocity_mps_quantiles"] if unique else [],
            component_id=int(component_ids[j]),
            component_multiple_events_same_node=bool(comp["multiple_events_at_same_node"]),
            node_indices=unique["node_indices"] if unique else [],
            peak_indices=unique["peak_indices"] if unique else [],
            incoming_branches=branches, qualified_incoming_directions=len(branches),
            incoming_predecessor_counts=pred_counts,
            dual_direction_arrival=qualified_dual,
            two_sided_incoming_links=two_sided_input,
            possible_collision=any_path_collision,
            arrival_identity_ambiguous=any_path_collision or any_start_ambiguity or any(v > 1 for v in pred_counts.values()),
            path_start_ambiguity=any_start_ambiguity,
            identity_semantics="one native checkpoint peak; never an inferred initiation count",
            support_method=VERSION))
    return result
