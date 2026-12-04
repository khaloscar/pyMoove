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


def detect_bin_interactions(
        positions: pd.DataFrame,
        bin_statistics: pd.DataFrame,
        bins,
        max_bin_interaction_distance: float = 2.0,
        bout_interval: int = 20,
        cooldown: int = 30,
        exchange_window: float = 23.0,
        max_bin_distance: float = 1.0,
        minimum_distance_change: float = 0.5,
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

    data = positions[["cow_id", "relative_time_s", "timestamp", "x", "y"]].copy()
    data["cow_id"] = data["cow_id"].astype(str)
    data["relative_time_s"] = pd.to_numeric(data["relative_time_s"], errors="coerce")
    data["timestamp"] = pd.to_datetime(
        data["timestamp"], utc=True, errors="coerce"
    )
    data = data.dropna(subset=["cow_id", "relative_time_s", "timestamp", "x", "y"])
    data = data.sort_values("relative_time_s", kind="stable")

    T = data["relative_time_s"].to_numpy(dtype=float)
    X = data["x"].to_numpy()
    Y = data["y"].to_numpy()
    DT = data["timestamp"].array

    # Global integer cow codes
    C, cow_names = pd.factorize(data["cow_id"], sort=False)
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

    cow_order = np.argsort(C, kind="stable")  # keeps time order per cow
    sorted_c = C[cow_order]
    starts = np.searchsorted(sorted_c, np.arange(n_cows), side="left")
    ends = np.searchsorted(sorted_c, np.arange(n_cows), side="right")

    for k in range(n_cows):
        sel = cow_order[starts[k]:ends[k]]
        tracks[k] = (T[sel], X[sel], Y[sel])

    minimum_required_fixes = 1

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
                ((br - bl) >= minimum_required_fixes)
                & ((ar - al) >= minimum_required_fixes)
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
            "repl_id", "reactor_cow_id", "bin", "timestamp",
            "actor_cow_id", "bout_interval",
        ],
    )

    result = result.astype({
        "repl_id": "string",
        "reactor_cow_id": "string",
        "actor_cow_id": "string",
        "bin": "int32",
        "bout_interval": "float64",
    })

    result["timestamp"] = pd.to_datetime(
        result["timestamp"], utc=True
    ).astype("datetime64[us, UTC]")

    return result
    

def validate_bin_interactions(
    replacements: pd.DataFrame,
    bin_interactions: pd.DataFrame,
    acceptance_interval: int = 30,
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
        cow_match = (
            (bin_events['reactor_cow_id'] == replacement['reactor_cow_id']) &
            (bin_events['actor_cow_id'] == replacement['actor_cow_id'])
        )

        matching_events = bin_events[cow_match]

        # Check time difference
        time_difference = (
            matching_events['timestamp'] - replacement['timestamp']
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

    precision = true_bin_interactions / len(bin_interactions)

    print(f"Detected bin interactions: {len(bin_interactions)}")
    print(f"Actual replacements: {len(replacements)}")
    print(f"Detected bin interactions labeled as real: {true_bin_interactions}")
    print(f"Ratio between true vs false interactions (precision): {precision}")
    #print(f"Detected replacements labeled as not real: {false_bin_interactions}")
    print()

    return label_mask, precision

def check_bin_interactions(
    replacements: pd.DataFrame,
    bin_interactions: pd.DataFrame,
    acceptance_interval: int = 30,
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
    detected_replacement_indices = []

    for i, replacement in replacements.iterrows():
        # Find detections involving the same two cows
        bin_events = interaction_by_bin.get(
            replacement['bin'],
            replacements.iloc[0:0]
        )

        # Then find detections involving the same two cows
        cow_match = (
            (bin_events['reactor_cow_id'] == replacement['reactor_cow_id']) &
            (bin_events['actor_cow_id'] == replacement['actor_cow_id'])
        )

        matching_events = bin_events[cow_match]

        # Check time difference
        time_difference = (
            matching_events['timestamp'] - replacement['timestamp']
        ).dt.total_seconds().abs()

        if (time_difference <= acceptance_interval).any():
            detected_count += 1
            detected_replacement_indices.append(i)
            if show_detections:
                print(f'Detected replacement between {replacement['actor_cow_id']} and {replacement['reactor_cow_id']} at {replacement['timestamp']}')


    recall = detected_count / len(replacements)
    
    #print(f"Actual replacements: {len(replacements)}")
    print(f"Bin interactions: {len(bin_interactions)}")
    print(f"{detected_count} / {len(replacements)} replacement events were detected")
    print(f'Recall: {recall}')
    print()

    detected_replacements_mask = replacements.index.isin(detected_replacement_indices)

    return detected_replacements_mask, recall


# ------------------ TESTING ------------------------------------
# Find times where several cows are within the rectangle defined by max_bin_interaction_distance at the same time. Pairs of cows are then analyzed

# Calculate the median position for both cows in the 4 given time intervals. 
# Calculate the distance between these median points and the bin position. Identify actor and reactor by looking at these distances. For actor: actor_before_time_window_distance > actor_feeding_time_window_distance, while for reactor: reactor_after_time_window_distance > reactor_feeding_time_window_distance 

# Check whether: reactor cow has feeding_min_points amount of points within the rectangle defined by feeding_max_bin_distance during reactor_feeding_time_window OR median position of reactor during reactor_feeding_time_window is within the feeding_max_bin_distance rectangle 
# Check whether: actor cow has feeding_min_points amount of points within the rectangle defined by feeding_max_bin_distance during actor_feeding_time_window OR median position of actor during actor_feeding_time_window is within the feeding_max_bin_distance rectangle

# Calculate the distance between the median positions in the two intervals for the actor/reactor cow respectively to see how far the cow has moved. 
# Check whether this distance is larger than minimum_distance_change.

type interval = tuple[float, float]
type rectangle = tuple[float, float]


def detect_bin_interactions_new(
        positions: pd.DataFrame,
        bin_statistics: pd.DataFrame,
        bins,
        max_bin_interaction_distance: tuple[float, float] = (3.0, 1.0),
        bout_interval: int = 23,
        cooldown: int = 30,
        reactor_feeding_time_window: tuple[float, float] = (-30, 0),
        reactor_after_time_window: tuple[float, float] = (30, 60),
        actor_before_time_window: tuple[float, float] = (-30, 0),
        actor_feeding_time_window: tuple[float, float] = (15, 45),
        feeding_max_bin_distance: tuple[float, float] = (1.0, 0.5),
        feeding_min_points: int = 5,
        minimum_distance_change: float = 0.5,
) -> pd.DataFrame:
    """Detect interactions between cows at feeding bins.

    Cow pairs are identified when they are simultaneously inside the
    interaction rectangle surrounding a bin.

    Four time windows are evaluated for each cow:

        Reactor:
            reactor_feeding_time_window
            reactor_after_time_window

        Actor:
            actor_before_time_window
            actor_feeding_time_window

    Actor identification:
        distance(actor_before, bin) > distance(actor_feeding, bin)

    Reactor identification:
        distance(reactor_after, bin) > distance(reactor_feeding, bin)

    Both cows must satisfy their respective feeding criteria:
        - At least feeding_min_points observations inside the feeding
          rectangle, OR
        - Their median feeding position is inside the feeding rectangle.

    Finally, the distance between the two median positions for each
    cow must exceed minimum_distance_change.

    All rectangles are axis-aligned and centered on the bin.

    Returns
    -------
    DataFrame with columns:
        repl_id, reactor_cow, bin, time, actor_cow, bout_interval
    """

    # --------------------------------------------------
    # 1. Validate parameters
    # --------------------------------------------------

    interaction_x, interaction_y = max_bin_interaction_distance
    feeding_x, feeding_y = feeding_max_bin_distance

    if min(interaction_x, interaction_y, feeding_x, feeding_y) < 0:
        raise ValueError("Rectangle dimensions must be non-negative.")

    if feeding_min_points < 0:
        raise ValueError("feeding_min_points must be non-negative.")

    windows = [
        reactor_feeding_time_window,
        reactor_after_time_window,
        actor_before_time_window,
        actor_feeding_time_window,
    ]

    for window in windows:
        if window[1] < window[0]:
            raise ValueError(f"Invalid time window: {window}")

    # --------------------------------------------------
    # 2. Clean and sort positions
    # --------------------------------------------------

    data = positions[["cow_id", "relative_time_s", "timestamp", "x", "y"]].copy()

    data["cow_id"] = data["cow_id"].astype(str)
    data["relative_time_s"] = pd.to_numeric(data["relative_time_s"], errors="coerce")
    data["x"] = pd.to_numeric(data["x"], errors="coerce")
    data["y"] = pd.to_numeric(data["y"], errors="coerce")

    data["timestamp"] = pd.to_datetime(
        data["timestamp"], utc=True, errors="coerce"
    )

    data = data.dropna(
        subset=["cow_id", "relative_time_s", "timestamp", "x", "y"]
    )

    data = data.sort_values("relative_time_s", kind="stable")

    if data.empty:
        return pd.DataFrame(columns=[
            "repl_id", "reactor_cow_id", "bin",
            "timestamp", "actor_cow_id", "bout_interval"
        ])

    T = data["relative_time_s"].to_numpy(dtype=float)
    X = data["x"].to_numpy(dtype=float)
    Y = data["y"].to_numpy(dtype=float)
    DT = data["timestamp"].array

    # Global integer cow codes
    C, cow_names = pd.factorize(data["cow_id"], sort=False)
    n_cows = len(cow_names)

    # --------------------------------------------------
    # 3. Spatial index
    # --------------------------------------------------

    x_order = np.argsort(X, kind="stable")
    x_sorted = X[x_order]

    # --------------------------------------------------
    # 4. Build per-cow tracks
    # --------------------------------------------------

    tracks = [None] * n_cows

    cow_order = np.argsort(C, kind="stable")
    sorted_c = C[cow_order]

    cow_starts = np.searchsorted(
        sorted_c, np.arange(n_cows), side="left"
    )
    cow_ends = np.searchsorted(
        sorted_c, np.arange(n_cows), side="right"
    )

    for k in range(n_cows):
        sel = cow_order[cow_starts[k]:cow_ends[k]]

        tracks[k] = (
            T[sel],
            X[sel],
            Y[sel],
        )

    # Bin lookup (avoid repeatedly filtering bin_statistics)
    bin_lookup = (
        bin_statistics
        .drop_duplicates("bin")
        .set_index("bin")
    )

    rows = []

    # --------------------------------------------------
    # 5. Iterate through bins
    # --------------------------------------------------

    for bin_id in bins:

        if bin_id not in bin_lookup.index:
            continue

        bin_row = bin_lookup.loc[bin_id]

        cx = float(bin_row["centroid_x"])
        cy = float(bin_row["centroid_y"])

        if not np.isfinite([cx, cy]).all():
            continue

        # ----------------------------------------------
        # 6. Find observations inside interaction rectangle
        # ----------------------------------------------

        lo = np.searchsorted(
            x_sorted,
            cx - interaction_x,
            side="left",
        )

        hi = np.searchsorted(
            x_sorted,
            cx + interaction_x,
            side="right",
        )

        indices = x_order[lo:hi]

        # Exact rectangle test
        inside = (
            (np.abs(X[indices] - cx) <= interaction_x)
            & (np.abs(Y[indices] - cy) <= interaction_y)
        )

        indices = np.sort(indices[inside])

        if len(indices) < 2:
            continue

        # ----------------------------------------------
        # 7. Remove duplicate (timestamp, cow) fixes
        # ----------------------------------------------

        times = T[indices]

        gid = np.r_[
            0,
            np.cumsum(times[1:] != times[:-1])
        ].astype(np.int64)

        key = gid * n_cows + C[indices]

        _, first = np.unique(key, return_index=True)

        if len(first) < len(indices):
            first.sort()
            indices = indices[first]
            times = times[first]

        codes = C[indices]
        datetimes = DT[indices]

        # ----------------------------------------------
        # 8. Identify simultaneous observations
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

        offsets = np.r_[
            0,
            np.cumsum(counts)
        ]

        n_candidates = int(offsets[-1])

        # ----------------------------------------------
        # 9. Construct candidate cow pairs
        # ----------------------------------------------

        left = np.empty(n_candidates, dtype=np.intp)
        right = np.empty_like(left)
        anchors = np.empty_like(left)

        for size in np.unique(sizes):

            selected = sizes == size

            a, b = np.triu_indices(int(size), k=1)

            destination = (
                offsets[:-1][selected, None]
                + np.arange(len(a))
            )

            base = starts[selected, None]

            left[destination] = base + a
            right[destination] = base + b
            anchors[destination] = base

        cow_u = codes[left]
        cow_v = codes[right]

        candidate_times = times[anchors]

        # ----------------------------------------------
        # 10. Evaluate the four time windows per cow
        # ----------------------------------------------

        n_rows = len(times)

        # Median distances to the bin
        actor_before_dist = np.full(n_rows, np.nan)
        actor_feeding_dist = np.full(n_rows, np.nan)

        reactor_feeding_dist = np.full(n_rows, np.nan)
        reactor_after_dist = np.full(n_rows, np.nan)

        # Movement distances between median positions
        actor_movement = np.full(n_rows, np.nan)
        reactor_movement = np.full(n_rows, np.nan)

        # Feeding criteria
        actor_feeding_ok = np.zeros(n_rows, dtype=bool)
        reactor_feeding_ok = np.zeros(n_rows, dtype=bool)

        # Only evaluate rows participating in candidate pairs
        in_multi = np.repeat(multiple, sizes_all)
        eval_rows = np.flatnonzero(in_multi)

        order = eval_rows[
            np.argsort(codes[eval_rows], kind="stable")
        ]

        sorted_codes = codes[order]

        cow_bounds = np.r_[
            0,
            np.flatnonzero(
                sorted_codes[1:] != sorted_codes[:-1]
            ) + 1,
            len(order),
        ]

        for s, e in zip(cow_bounds[:-1], cow_bounds[1:]):

            j = order[s:e]

            track_times, track_x, track_y = tracks[codes[j[0]]]

            t = times[j]

            # ------------------------------------------
            # Calculate window boundaries
            # ------------------------------------------

            # Reactor feeding window
            rf_lo = np.searchsorted(
                track_times,
                t + reactor_feeding_time_window[0],
                side="left",
            )

            rf_hi = np.searchsorted(
                track_times,
                t + reactor_feeding_time_window[1],
                side="right",
            )

            # Reactor after window
            ra_lo = np.searchsorted(
                track_times,
                t + reactor_after_time_window[0],
                side="left",
            )

            ra_hi = np.searchsorted(
                track_times,
                t + reactor_after_time_window[1],
                side="right",
            )

            # Actor before window
            ab_lo = np.searchsorted(
                track_times,
                t + actor_before_time_window[0],
                side="left",
            )

            ab_hi = np.searchsorted(
                track_times,
                t + actor_before_time_window[1],
                side="right",
            )

            # Actor feeding window
            af_lo = np.searchsorted(
                track_times,
                t + actor_feeding_time_window[0],
                side="left",
            )

            af_hi = np.searchsorted(
                track_times,
                t + actor_feeding_time_window[1],
                side="right",
            )

            # All four windows must contain at least one observation
            valid = (
                (rf_hi > rf_lo)
                & (ra_hi > ra_lo)
                & (ab_hi > ab_lo)
                & (af_hi > af_lo)
            )

            if not valid.any():
                continue

            jv = j[valid]

            # ------------------------------------------
            # Calculate four median positions
            # ------------------------------------------

            rfx, rfy = _windowed_median_xy(
                track_x, track_y,
                rf_lo[valid], rf_hi[valid],
            )

            rax, ray = _windowed_median_xy(
                track_x, track_y,
                ra_lo[valid], ra_hi[valid],
            )

            abx, aby = _windowed_median_xy(
                track_x, track_y,
                ab_lo[valid], ab_hi[valid],
            )

            afx, afy = _windowed_median_xy(
                track_x, track_y,
                af_lo[valid], af_hi[valid],
            )

            # ------------------------------------------
            # Calculate distances to bin
            # ------------------------------------------

            reactor_feeding_dist[jv] = np.hypot(
                rfx - cx, rfy - cy
            )

            reactor_after_dist[jv] = np.hypot(
                rax - cx, ray - cy
            )

            actor_before_dist[jv] = np.hypot(
                abx - cx, aby - cy
            )

            actor_feeding_dist[jv] = np.hypot(
                afx - cx, afy - cy
            )

            # ------------------------------------------
            # Calculate movement between median positions
            # ------------------------------------------

            reactor_movement[jv] = np.hypot(
                rax - rfx, ray - rfy
            )

            actor_movement[jv] = np.hypot(
                afx - abx, afy - aby
            )

            # ------------------------------------------
            # Feeding rectangle: count observations
            # ------------------------------------------

            # Calculate once per cow/bin, then use prefix sums
            feeding_inside = (
                (np.abs(track_x - cx) <= feeding_x)
                & (np.abs(track_y - cy) <= feeding_y)
            )

            prefix = np.empty(len(feeding_inside) + 1, dtype=np.int64)
            prefix[0] = 0
            np.cumsum(feeding_inside, dtype=np.int64, out=prefix[1:])

            reactor_point_counts = (
                prefix[rf_hi[valid]] - prefix[rf_lo[valid]]
            )

            actor_point_counts = (
                prefix[af_hi[valid]] - prefix[af_lo[valid]]
            )

            # ------------------------------------------
            # Feeding rectangle: median position test
            # ------------------------------------------

            reactor_median_inside = (
                (np.abs(rfx - cx) <= feeding_x)
                & (np.abs(rfy - cy) <= feeding_y)
            )

            actor_median_inside = (
                (np.abs(afx - cx) <= feeding_x)
                & (np.abs(afy - cy) <= feeding_y)
            )

            reactor_feeding_ok[jv] = (
                (reactor_point_counts >= feeding_min_points)
                | reactor_median_inside
            )

            actor_feeding_ok[jv] = (
                (actor_point_counts >= feeding_min_points)
                | actor_median_inside
            )

        # ----------------------------------------------
        # 11. Identify actor and reactor for each pair
        # ----------------------------------------------

        ab_u = actor_before_dist[left]
        af_u = actor_feeding_dist[left]

        rf_u = reactor_feeding_dist[left]
        ra_u = reactor_after_dist[left]

        ab_v = actor_before_dist[right]
        af_v = actor_feeding_dist[right]

        rf_v = reactor_feeding_dist[right]
        ra_v = reactor_after_dist[right]

        # Actor criteria
        u_is_actor = (
            (ab_u > af_u)
            & (actor_movement[left] > minimum_distance_change)
            & actor_feeding_ok[left]
        )

        v_is_actor = (
            (ab_v > af_v)
            & (actor_movement[right] > minimum_distance_change)
            & actor_feeding_ok[right]
        )

        # Reactor criteria
        u_is_reactor = (
            (ra_u > rf_u)
            & (reactor_movement[left] > minimum_distance_change)
            & reactor_feeding_ok[left]
        )

        v_is_reactor = (
            (ra_v > rf_v)
            & (reactor_movement[right] > minimum_distance_change)
            & reactor_feeding_ok[right]
        )

        # A valid interaction must have one actor and one reactor
        orientation_uv = u_is_actor & v_is_reactor
        orientation_vu = v_is_actor & u_is_reactor

        # Reject ambiguous cases where both orientations qualify
        accepted = np.flatnonzero(
            orientation_uv ^ orientation_vu
        )

        if len(accepted) == 0:
            continue

        actor = np.where(
            orientation_uv[accepted],
            cow_u[accepted],
            cow_v[accepted],
        )

        reactor = np.where(
            orientation_uv[accepted],
            cow_v[accepted],
            cow_u[accepted],
        )

        # ----------------------------------------------
        # 12. Sequential per-pair cooldown
        # ----------------------------------------------

        cooldown_until = {}

        for k, i in enumerate(accepted):

            pair = (
                min(cow_u[i], cow_v[i]),
                max(cow_u[i], cow_v[i]),
            )

            time = candidate_times[i]

            if time < cooldown_until.get(pair, -np.inf):
                continue

            rows.append((
                "",
                str(cow_names[reactor[k]]),
                bin_id,
                datetimes[anchors[i]],
                str(cow_names[actor[k]]),
                bout_interval,
            ))

            cooldown_until[pair] = time + cooldown

    # --------------------------------------------------
    # 13. Construct final DataFrame
    # --------------------------------------------------

    result = pd.DataFrame(
        rows,
        columns=[
            "repl_id",
            "reactor_cow_id",
            "bin",
            "timestamp",
            "actor_cow_id",
            "bout_interval",
        ],
    )

    result = result.astype({
        "repl_id": "string",
        "reactor_cow_id": "string",
        "actor_cow_id": "string",
        "bin": "int32",
        "bout_interval": "float64",
    })

    result["timestamp"] = pd.to_datetime(
        result["timestamp"], utc=True
    ).astype("datetime64[us, UTC]")

    return result
