from collections.abc import Mapping
import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view

#Column information for data['positions']:
#                        dtype
#NIDs                   string
#IDs                    string      This is the cow_id we are interested in
#Time                  float64
#x                     float64
#y                     float64
#Inter                    bool
#velocity              float64
#datetime  datetime64[us, UTC]

# Parameters
# Inter cow distance
# Feeding bin distance
# Interaction time criterion



def _windowed_median_xy(
        x: np.ndarray,
        y: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Median of x[lo:hi] and y[lo:hi] for many windows at once.

    Windows are grouped by their length, so each group becomes one 2-D array
    (via a strided view, only the selected rows are copied) and one
    np.median call. Every window must satisfy hi > lo.
    """
    counts = hi - lo
    med_x = np.empty(len(lo), dtype=float)
    med_y = np.empty(len(lo), dtype=float)

    for c in np.unique(counts):
        c = int(c)
        sel = np.flatnonzero(counts == c)
        starts = lo[sel]
        med_x[sel] = np.median(sliding_window_view(x, c)[starts], axis=1)
        med_y[sel] = np.median(sliding_window_view(y, c)[starts], axis=1)

    return med_x, med_y


def detect_bin_interactions_new_optimized(
        positions: pd.DataFrame,
        bin_statistics: pd.DataFrame,
        bins,
        max_bin_interaction_distance: float = 2.0,
        bout_interval: int = 20,
        cooldown: int = 30,
        require_exchange: bool = True,
        exchange_window: float = 23.0,
        max_bin_distance: float = 1.0,
        minimum_distance_change: float = 0.5,
        minimum_track_fixes: int = 2,
) -> pd.DataFrame:
    """Optimized detection of feeding-bin interactions (v2 exchange logic).

    Parameters
    ----------
    max_bin_interaction_distance:
        Radius (m) around the bin centroid within which fixes are considered
        when looking for cows present at the same timestamp.
    max_bin_distance:
        Used by the exchange check only: the reactor's median position before
        and the actor's median position after the event must be within this
        distance of the bin.
    require_exchange:
        Per cow, the median (x, y) position in the window before the event
        [t - exchange_window, t] and after it
        [t + bout_interval, t + bout_interval + exchange_window] is
        compared by its distance to the bin. The reactor is closer before
        and farther after; the actor is the reverse. Both must change by at
        least ``minimum_distance_change`` and have at least
        ``minimum_track_fixes`` fixes in each window.

    Returns
    -------
    DataFrame with columns repl_id, reactor_cow, bin, time, actor_cow,
    bout_interval.
    """

    # --------------------------------------------------
    # 1. Clean and sort positions once (as in v2)
    # --------------------------------------------------

    data = positions[["IDs", "Time", "datetime", "x", "y"]].copy()
    data["IDs"] = data["IDs"].astype(str)
    data["Time"] = pd.to_numeric(data["Time"], errors="coerce")
    data["datetime"] = pd.to_datetime(
        data["datetime"], utc=True, errors="coerce"
    )
    data = data.dropna(subset=["IDs", "Time", "datetime", "x", "y"])
    data = data.sort_values("Time", kind="stable")

    T = data["Time"].to_numpy(dtype=float)
    X = data["x"].to_numpy()
    Y = data["y"].to_numpy()
    DT = data["datetime"].array

    # Global integer cow codes
    C, cow_names = pd.factorize(data["IDs"], sort=False)
    n_cows = len(cow_names)

    # --------------------------------------------------
    # 2. Spatial index (sorted x for binary search)
    # --------------------------------------------------

    x_order = np.argsort(X, kind="stable")
    x_sorted = X[x_order]

    eps = (
        np.finfo(X.dtype).eps
        if np.issubdtype(X.dtype, np.floating)
        else np.finfo(float).eps
    )

    # --------------------------------------------------
    # 3. Per-cow tracks (sorted by time), built once
    # --------------------------------------------------

    tracks = [None] * n_cows

    if require_exchange:
        cow_order = np.argsort(C, kind="stable")  # keeps time order per cow
        sorted_c = C[cow_order]
        starts = np.searchsorted(sorted_c, np.arange(n_cows), side="left")
        ends = np.searchsorted(sorted_c, np.arange(n_cows), side="right")

        for k in range(n_cows):
            sel = cow_order[starts[k]:ends[k]]
            tracks[k] = (T[sel], X[sel], Y[sel])

    need_fixes = max(int(minimum_track_fixes), 1)

    rows = []

    # --------------------------------------------------
    # 4. Iterate through feeding bins
    # --------------------------------------------------

    for bin_id in bins:

        bin_row = bin_statistics.loc[bin_statistics["bin"] == bin_id]

        if bin_row.empty:
            continue

        cx = float(bin_row.iloc[0]["centroid_x"])
        cy = float(bin_row.iloc[0]["centroid_y"])

        if not np.isfinite([cx, cy]).all():
            continue

        if max_bin_interaction_distance < 0:
            continue

        # ----------------------------------------------
        # 5. Spatial binary search + exact circle test
        # ----------------------------------------------

        padding = 8 * eps * max(1.0, abs(cx), max_bin_interaction_distance)

        lo = np.searchsorted(
            x_sorted, cx - max_bin_interaction_distance - padding,
            side="left",
        )
        hi = np.searchsorted(
            x_sorted, cx + max_bin_interaction_distance + padding,
            side="right",
        )

        indices = x_order[lo:hi]

        dist_sq = (X[indices] - cx) ** 2 + (Y[indices] - cy) ** 2
        indices = indices[dist_sq <= max_bin_interaction_distance ** 2]

        # Data is already time-sorted, so sorting the indices restores
        # (time, original order) ordering
        indices = np.sort(indices)

        if len(indices) < 2:
            continue

        # ----------------------------------------------
        # 6. Drop duplicate (timestamp, cow) fixes,
        #    keeping the first occurrence (as v2 does)
        # ----------------------------------------------

        times = T[indices]
        gid = np.r_[0, np.cumsum(times[1:] != times[:-1])].astype(np.int64)
        key = gid * n_cows + C[indices]

        _, first = np.unique(key, return_index=True)

        if len(first) < len(indices):
            first.sort()
            indices = indices[first]
            times = times[first]

        codes = C[indices]
        datetimes = DT[indices]

        # ----------------------------------------------
        # 7. Simultaneous observations
        # ----------------------------------------------

        boundaries = np.r_[
            0,
            np.flatnonzero(times[1:] != times[:-1]) + 1,
            len(times),
        ]

        starts_all = boundaries[:-1]
        sizes_all = np.diff(boundaries)

        multiple = sizes_all >= 2

        if not multiple.any():
            continue

        starts = starts_all[multiple]
        sizes = sizes_all[multiple]

        counts = sizes * (sizes - 1) // 2
        offsets = np.r_[0, np.cumsum(counts)]
        n_candidates = int(offsets[-1])

        # ----------------------------------------------
        # 8. Vectorized candidate pair construction
        # ----------------------------------------------

        left = np.empty(n_candidates, dtype=np.intp)
        right = np.empty_like(left)
        anchors = np.empty_like(left)

        for size in np.unique(sizes):
            selected = sizes == size
            a, b = np.triu_indices(int(size), k=1)

            destination = offsets[:-1][selected, None] + np.arange(len(a))
            base = starts[selected, None]

            left[destination] = base + a
            right[destination] = base + b
            anchors[destination] = base

        cow_u = codes[left]
        cow_v = codes[right]
        candidate_times = times[anchors]

        # ----------------------------------------------
        # 9. Vectorized exchange evaluation (v2 logic)
        # ----------------------------------------------
        # After de-duplication every (cow, timestamp) is exactly one row,
        # so before/after bin distances are computed once per row and then
        # looked up for every pair that row takes part in.

        if require_exchange:

            n_rows = len(times)
            before = np.full(n_rows, np.nan)
            after = np.full(n_rows, np.nan)

            in_multi = np.repeat(multiple, sizes_all)
            eval_rows = np.flatnonzero(in_multi)

            order = eval_rows[np.argsort(codes[eval_rows], kind="stable")]
            sorted_codes = codes[order]

            cow_bounds = np.r_[
                0,
                np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1,
                len(order),
            ]

            for s, e in zip(cow_bounds[:-1], cow_bounds[1:]):

                j = order[s:e]
                track_times, track_x, track_y = tracks[codes[j[0]]]
                t = times[j]

                bl = np.searchsorted(
                    track_times, t - exchange_window, side="left")
                br = np.searchsorted(track_times, t, side="right")
                al = np.searchsorted(
                    track_times, t + bout_interval, side="left")
                ar = np.searchsorted(
                    track_times, t + bout_interval + exchange_window,
                    side="right",
                )

                valid = (
                    ((br - bl) >= need_fixes)
                    & ((ar - al) >= need_fixes)
                )

                if not valid.any():
                    continue

                jv = j[valid]

                mxb, myb = _windowed_median_xy(
                    track_x, track_y, bl[valid], br[valid])
                mxa, mya = _windowed_median_xy(
                    track_x, track_y, al[valid], ar[valid])

                before[jv] = np.sqrt((mxb - cx) ** 2 + (myb - cy) ** 2)
                after[jv] = np.sqrt((mxa - cx) ** 2 + (mya - cy) ** 2)

            b_u, b_v = before[left], before[right]
            a_u, a_v = after[left], after[right]

            # Reactor: closer before and farther after (strict, as in v2).
            # NaNs (too few fixes) fail every comparison -> rejected.
            u_is_reactor = (b_u < b_v) & (a_u > a_v)
            v_is_reactor = (b_u > b_v) & (a_u < a_v)

            reactor = np.where(u_is_reactor, cow_u, cow_v)
            actor = np.where(u_is_reactor, cow_v, cow_u)

            reactor_before = np.where(u_is_reactor, b_u, b_v)
            reactor_after = np.where(u_is_reactor, a_u, a_v)
            actor_before = np.where(u_is_reactor, b_v, b_u)
            actor_after = np.where(u_is_reactor, a_v, a_u)

            accepted = np.flatnonzero(
                (u_is_reactor | v_is_reactor)
                & (reactor_before <= max_bin_distance)
                & (actor_after <= max_bin_distance)
                & ((reactor_after - reactor_before)
                   >= minimum_distance_change)
                & ((actor_after - actor_before)
                   <= -minimum_distance_change)
            )

        else:

            reactor = cow_u
            actor = cow_v
            accepted = range(n_candidates)

        # ----------------------------------------------
        # 10. Sequential per-pair cooldown
        # ----------------------------------------------

        cooldown_until = {}

        for i in accepted:

            pair = (
                min(cow_u[i], cow_v[i]),
                max(cow_u[i], cow_v[i]),
            )

            time = candidate_times[i]

            if time < cooldown_until.get(pair, -np.inf):
                continue

            rows.append((
                "",
                str(cow_names[reactor[i]]),
                bin_id,
                datetimes[anchors[i]],
                str(cow_names[actor[i]]),
                bout_interval,
            ))

            cooldown_until[pair] = time + cooldown

    # --------------------------------------------------
    # 11. Final DataFrame
    # --------------------------------------------------

    result = pd.DataFrame(
        rows,
        columns=[
            "repl_id", "reactor_cow", "bin", "time",
            "actor_cow", "bout_interval",
        ],
    )

    result = result.astype({
        "repl_id": "string",
        "reactor_cow": "string",
        "actor_cow": "string",
        "bin": "int32",
        "bout_interval": "float64",
    })

    result["time"] = pd.to_datetime(
        result["time"], utc=True
    ).astype("datetime64[us, UTC]")

    return result
    

def validate_bin_interactions(
    replacements: pd.DataFrame,
    bin_interactions: pd.DataFrame,
    acceptance_interval: int = 30,
    cow_role_matters: bool=False,
) -> dict[str, pd.DataFrame]:
    """Calculate the recall of detected replacement events.

    An actual replacement is considered detected if there is at least
    one detected event with the same reactor and actor cows and a
    timestamp within +/- acceptance_interval seconds.

    Returns
    -------
    float
        Recall between 0.0 and 1.0.
    """

    if replacements.empty:
        print("Replacements dataframe is empty")
        return

    if bin_interactions.empty:
        print("Bin_interactions dataframe is empty")
        return

    #validated_bin_interactions = bin_interactions.copy()

    interaction_by_bin = {
        bin_value: group
        for bin_value, group in bin_interactions.groupby('bin')
    }

    validated_indices = []

    for _, replacement in replacements.iterrows():

        bin_events = interaction_by_bin.get(
            replacement['bin'],
            bin_interactions.iloc[0:0]
        )

        # Then find detections involving the same two cows
        if cow_role_matters:
            cow_match = (
                (bin_events['reactor_cow'] == replacement['reactor_cow']) &
                (bin_events['actor_cow'] == replacement['actor_cow'])
            )
        else:
            cow_match = (
                (
                    (bin_events['reactor_cow'] == replacement['reactor_cow']) &
                    (bin_events['actor_cow'] == replacement['actor_cow'])
                ) |
                (
                    (bin_events['reactor_cow'] == replacement['actor_cow']) &
                    (bin_events['actor_cow'] == replacement['reactor_cow'])
                )
            )

        matching_events = bin_events[cow_match]

        # Check time difference
        time_difference = (
            matching_events['time'] - replacement['time']
        ).dt.total_seconds().abs()

        validated_events = matching_events[
            time_difference <= acceptance_interval
        ]

        for i in validated_events.index:
            bin_interactions.loc[i, 'repl_id'] = replacement['repl_id']

        if not validated_events.empty:
            validated_indices.extend(validated_events.index)

    label_mask = bin_interactions.index.isin(validated_indices)
    true_bin_interactions = label_mask.sum()
    false_bin_interactions = len(bin_interactions) - true_bin_interactions

    print(f"Detected replacements: {len(bin_interactions)}")
    print(f"Actual replacements: {len(replacements)}")
    print(f"Detected replacements labeled as real: {true_bin_interactions}")
    print(f"Detected replacements labeled as not real: {false_bin_interactions}")
    print()

    return label_mask

def check_bin_interactions(
    replacements: pd.DataFrame,
    bin_interactions: pd.DataFrame,
    acceptance_interval: int = 30,
    cow_role_matters: bool=False,
    show_detections: bool = False
) -> float:
    """Calculate the recall of detected replacement events.

    An actual replacement is considered detected if there is at least
    one detected event with the same reactor and actor cows and a
    timestamp within +/- acceptance_interval seconds.

    Returns
    -------
    float
        Recall between 0.0 and 1.0.
    """
    if replacements.empty:
        print("Replacements dataframe is empty")
        return

    if bin_interactions.empty:
        print("Bin_interactions dataframe is empty")
        return

    interaction_by_bin = {
            bin_value: group
            for bin_value, group in bin_interactions.groupby('bin')
        }

    detected_count = 0

    for _, replacement in replacements.iterrows():
        # Find detections involving the same two cows
        bin_events = interaction_by_bin.get(
            replacement['bin'],
            replacements.iloc[0:0]
        )

        # Then find detections involving the same two cows
        if cow_role_matters:
            cow_match = (
                (bin_events['reactor_cow'] == replacement['reactor_cow']) &
                (bin_events['actor_cow'] == replacement['actor_cow'])
            )
        else:
            cow_match = (
                (
                    (bin_events['reactor_cow'] == replacement['reactor_cow']) &
                    (bin_events['actor_cow'] == replacement['actor_cow'])
                ) |
                (
                    (bin_events['reactor_cow'] == replacement['actor_cow']) &
                    (bin_events['actor_cow'] == replacement['reactor_cow'])
                )
            )

        matching_events = bin_events[cow_match]

        # Check time difference
        time_difference = (
            matching_events['time'] - replacement['time']
        ).dt.total_seconds().abs()

        if (time_difference <= acceptance_interval).any():
            detected_count += 1
            if show_detections:
                print(f'Detected replacement between {replacement['actor_cow']} and {replacement['reactor_cow']} at {replacement['time']}')

    print(f"Actual replacements: {len(replacements)}")
    print(f"Bin interactions: {len(bin_interactions)}")
    print(f"{detected_count} / {len(replacements)} replacement events were detected")
    print()

    return detected_count / len(replacements)


def detect_bin_interactions_old_optimized(
        positions: pd.DataFrame,
        bin_statistics: pd.DataFrame,
        bins,
        max_bin_distance: float = 1.0,
        bout_interval: int = 20,
        cooldown: int = 30,
        require_exchange: bool = True,
        exchange_window: float = 23.0,
        minimum_distance_change: float = 0.5,
        minimum_track_fixes: int = 2,
) -> pd.DataFrame:
    """The optimized v2 detect_bin_interactions(), for internal use only
    Verification results: 


    bin_interactions DataFrame verification and runtime:
        Running Original...
        Detected interactions: 10,038
        Runtime: 67.813 s

        Running V2...
        Detected interactions: 10,038
        Runtime: 1.748 s

        VERIFIED: Identical bin interactions.


    validate bin interactions from interaction detection:
        Validating Original...
        Actual replacements: 111
        Bin interactions: 10038
        80 / 111 replacement events were detected

        Detected replacements: 10038
        Actual replacements: 111
        Detected replacements labeled as real: 97
        Detected replacements labeled as not real: 9941


        Validating V2...
        Actual replacements: 111
        Bin interactions: 10038
        80 / 111 replacement events were detected

        Detected replacements: 10038
        Actual replacements: 111
        Detected replacements labeled as real: 97
        Detected replacements labeled as not real: 9941


        VERIFIED: Identical recall, labels and replacement IDs.


        gos_event tables verification:
            Building GOS events for Original...
            GOS events: 10,038
            Runtime: 17.925 s

            Building GOS events for V2...
            GOS events: 10,038
            Runtime: 18.745 s

            VERIFIED: Identical GOS event tables.

        feature table verification:

            Building feature table for Original...
            Feature table shape: (10038, 27)
            Runtime: 10.363 s
            label
            0    9941
            1      97
            Name: count, dtype: int64

            Building feature table for V2...
            Feature table shape: (10038, 27)
            Runtime: 10.142 s
            label
            0    9941
            1      97
            Name: count, dtype: int64

            VERIFIED: Identical labelled feature tables.

        train / test split equality:

            VERIFIED: Identical X
            VERIFIED: Identical X_train
            VERIFIED: Identical X_test
            VERIFIED: Identical y_demo
            VERIFIED: Identical y_train
            VERIFIED: Identical y_test

        FULL PREPROCESSING PIPELINE VERIFIED.

    BENCHMARKS:

                            Original:       V2	        Speedup
        Detection:  	    67.813	        1.748	    38.789
        Validation: 	    0.269	        0.317	    0.847
        GOS event_table	    17.925	        18.745	    0.956
        Feature_table:	    10.363	        10.142	    1.022
        Total:              96.369	        30.952	    3.113

        """

    # --------------------------------------------------
    # 1. Prepare spatial index
    # --------------------------------------------------

    x = positions["x"].to_numpy()
    y = positions["y"].to_numpy()

    # Sort x-coordinates once for spatial binary searches
    x_order = np.argsort(x)
    x_sorted = x[x_order]

    # Numerical tolerance for spatial prefiltering
    eps = (
        np.finfo(x.dtype).eps
        if np.issubdtype(x.dtype, np.floating)
        else np.finfo(float).eps
    )

    # --------------------------------------------------
    # 2. Prepare sorted cow trajectories
    # --------------------------------------------------

    cow_tracks = {}

    if require_exchange:

        position_data = positions[
            ["IDs", "Time", "datetime", "x", "y"]
        ].copy()

        position_data["IDs"] = (
            position_data["IDs"].astype(str)
        )

        position_data["Time"] = pd.to_numeric(
            position_data["Time"],
            errors="coerce",
        )

        position_data["datetime"] = pd.to_datetime(
            position_data["datetime"],
            utc=True,
            errors="coerce",
        )

        position_data = position_data.dropna()

        for cow_id, group in position_data.groupby(
            "IDs", sort=False
        ):

            group = group.sort_values("Time")

            cow_tracks[str(cow_id)] = (
                group["Time"].to_numpy(dtype=float),
                group["x"].to_numpy(),
                group["y"].to_numpy(),
            )

        del position_data

    rows = []

    # --------------------------------------------------
    # 3. Iterate through feeding bins
    # --------------------------------------------------

    for bin_id in bins:

        bin_row = bin_statistics.loc[
            bin_statistics["bin"] == bin_id
        ]

        if bin_row.empty:
            continue

        cx = float(bin_row.iloc[0]["centroid_x"])
        cy = float(bin_row.iloc[0]["centroid_y"])

        if not np.isfinite([cx, cy]).all():
            continue

        if max_bin_distance < 0:
            continue

        # ----------------------------------------------
        # 4. Spatial binary search
        # ----------------------------------------------

        padding = 8 * eps * max(
            1.0, abs(cx), max_bin_distance
        )

        lo = np.searchsorted(
            x_sorted,
            cx - max_bin_distance - padding,
            side="left",
        )

        hi = np.searchsorted(
            x_sorted,
            cx + max_bin_distance + padding,
            side="right",
        )

        indices = x_order[lo:hi]

        # Exact circular distance criterion
        distances = np.sqrt(
            (x[indices] - cx)**2
            + (y[indices] - cy)**2
        )

        indices = indices[
            distances <= max_bin_distance
        ]

        # Restore original row order before sorting by time
        indices = np.sort(indices)

        if len(indices) < 2:
            continue

        nearby = (
            positions.iloc[indices][
                ["IDs", "Time", "datetime"]
            ]
            .sort_values("Time")
        )

        times = nearby["Time"].to_numpy(dtype=float)
        datetimes = nearby["datetime"].array

        # Replace string IDs with integer codes
        cow_codes, cow_names = pd.factorize(
            nearby["IDs"].astype(str),
            sort=False,
        )

        # ----------------------------------------------
        # 5. Identify simultaneous observations
        # ----------------------------------------------

        boundaries = np.r_[
            0,
            np.flatnonzero(
                times[1:] != times[:-1]
            ) + 1,
            len(times),
        ]

        starts = boundaries[:-1]
        sizes = np.diff(boundaries)

        multiple = sizes >= 2

        starts = starts[multiple]
        sizes = sizes[multiple]

        # Number of possible cow pairs at each timestamp
        counts = sizes * (sizes - 1) // 2

        offsets = np.r_[
            0,
            np.cumsum(counts),
        ]

        n_candidates = int(offsets[-1])

        if n_candidates == 0:
            continue

        # ----------------------------------------------
        # 6. Vectorized candidate pair construction
        # ----------------------------------------------

        left = np.empty(n_candidates, dtype=np.intp)
        right = np.empty_like(left)
        anchors = np.empty_like(left)

        for size in np.unique(sizes):

            selected = sizes == size

            a, b = np.triu_indices(
                int(size), k=1
            )

            destination = (
                offsets[:-1][selected, None]
                + np.arange(len(a))
            )

            base = starts[selected, None]

            left[destination] = base + a
            right[destination] = base + b
            anchors[destination] = base

        cow_u = cow_codes[left]
        cow_v = cow_codes[right]

        candidate_times = times[anchors]

        # ----------------------------------------------
        # 7. Vectorized exchange evaluation
        # ----------------------------------------------

        if require_exchange:

            # Combine both cows from every candidate
            codes = np.r_[cow_u, cow_v]

            evaluation_times = np.r_[
                candidate_times,
                candidate_times,
            ]

            before = np.full(
                2 * n_candidates, np.nan
            )

            change = np.full(
                2 * n_candidates, np.nan
            )

            # Group candidate evaluations by cow
            order = np.argsort(
                codes, kind="stable"
            )

            sorted_codes = codes[order]

            boundaries = np.r_[
                0,
                np.flatnonzero(
                    sorted_codes[1:] != sorted_codes[:-1]
                ) + 1,
                len(order),
            ]

            for start, end in zip(
                boundaries[:-1],
                boundaries[1:],
            ):

                j = order[start:end]

                cow_id = str(
                    cow_names[codes[j[0]]]
                )

                track = cow_tracks.get(cow_id)

                if track is None:
                    continue

                track_times, track_x, track_y = track

                distances = np.sqrt(
                    (track_x - cx)**2
                    + (track_y - cy)**2
                )

                # Preserve the original prefix-sum approach
                prefix = np.empty(
                    len(distances) + 1,
                    dtype=float,
                )

                prefix[0] = 0.0

                np.cumsum(
                    distances.astype(float, copy=False),
                    out=prefix[1:],
                )

                t = evaluation_times[j]

                # Before window
                bl = np.searchsorted(
                    track_times,
                    t - exchange_window,
                    side="left",
                )

                br = np.searchsorted(
                    track_times,
                    t,
                    side="right",
                )

                # After window
                al = np.searchsorted(
                    track_times,
                    t + bout_interval,
                    side="left",
                )

                ar = np.searchsorted(
                    track_times,
                    t + bout_interval + exchange_window,
                    side="right",
                )

                n_before = br - bl
                n_after = ar - al

                valid = (
                    (n_before >= minimum_track_fixes)
                    & (n_after >= minimum_track_fixes)
                    & (n_before > 0)
                    & (n_after > 0)
                )

                before_mean = (
                    prefix[br[valid]]
                    - prefix[bl[valid]]
                ) / n_before[valid]

                after_mean = (
                    prefix[ar[valid]]
                    - prefix[al[valid]]
                ) / n_after[valid]

                before[j[valid]] = before_mean

                change[j[valid]] = (
                    after_mean - before_mean
                )

            # Determine roles simultaneously
            u_is_reactor = (
                before[:n_candidates]
                <= before[n_candidates:]
            )

            reactor = np.where(
                u_is_reactor,
                cow_u,
                cow_v,
            )

            actor = np.where(
                u_is_reactor,
                cow_v,
                cow_u,
            )

            reactor_change = np.where(
                u_is_reactor,
                change[:n_candidates],
                change[n_candidates:],
            )

            actor_change = np.where(
                u_is_reactor,
                change[n_candidates:],
                change[:n_candidates],
            )

            accepted = np.flatnonzero(
                (reactor_change >= minimum_distance_change)
                & (actor_change <= -minimum_distance_change)
            )

        else:

            reactor = cow_u
            actor = cow_v

            accepted = range(n_candidates)

        # ----------------------------------------------
        # 8. Sequential cooldown evaluation
        # ----------------------------------------------

        cooldown_until = {}

        for i in accepted:

            pair = (
                min(cow_u[i], cow_v[i]),
                max(cow_u[i], cow_v[i]),
            )

            time = candidate_times[i]

            if time < cooldown_until.get(pair, -np.inf):
                continue

            rows.append((
                "",
                str(cow_names[reactor[i]]),
                bin_id,
                datetimes[anchors[i]],
                str(cow_names[actor[i]]),
                bout_interval,
            ))

            cooldown_until[pair] = time + cooldown

    # --------------------------------------------------
    # 9. Construct final DataFrame
    # --------------------------------------------------

    result = pd.DataFrame(
        rows,
        columns=[
            "repl_id",
            "reactor_cow",
            "bin",
            "time",
            "actor_cow",
            "bout_interval",
        ],
    )

    result = result.astype({
        "repl_id": "string",
        "reactor_cow": "string",
        "actor_cow": "string",
        "bin": "int32",
        "bout_interval": "float64",
    })

    result["time"] = pd.to_datetime(
        result["time"],
        utc=True,
    ).astype("datetime64[us, UTC]")

    return result

