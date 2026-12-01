from collections.abc import Mapping
import numpy as np
import pandas as pd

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

def _exchange_roles_v2(
    cow_positions: dict[str, pd.DataFrame],
    cow_1: str,
    cow_2: str,
    cx: float,
    cy: float,
    event_time: float,
    bout_interval: float,
    exchange_window: float,
    max_bin_distance: float,
    minimum_distance_change: float,
    minimum_track_fixes: int,
) -> tuple[str, str] | None:
    """Identify the departing and approaching cow in a candidate event."""

    before_start = event_time - exchange_window
    before_end = event_time
    after_start = event_time + bout_interval
    after_end = after_start + exchange_window

    before_distances: dict[str, float] = {}
    after_distances: dict[str, float] = {}

    for cow_id in (cow_1, cow_2):
        positions = cow_positions[cow_id]

        if positions is None:
            return None

        times = positions['times']
        x = positions['x']
        y = positions['y']

        before_start_index = np.searchsorted(times, before_start, side='left')
        before_end_index = np.searchsorted(times, before_end, side='right')
        after_start_index = np.searchsorted(times, after_start, side='left')
        after_end_index = np.searchsorted(times, after_end, side='right')

        before_count = before_end_index - before_start_index
        after_count = after_end_index - after_start_index

        if (
            before_count < minimum_track_fixes
            or after_count < minimum_track_fixes
        ):
            return None
        
        before_median_x = np.median(
            x[before_start_index:before_end_index]
        )

        before_median_y = np.median(
            y[before_start_index:before_end_index]
        )

        after_median_x = np.median(
            x[after_start_index:after_end_index]
        )

        after_median_y = np.median(
            y[after_start_index:after_end_index]
        )



        before_bin_distance = np.sqrt((before_median_x - cx) ** 2 + (before_median_y - cy) ** 2)
        after_bin_distance = np.sqrt((after_median_x - cx) ** 2 + (after_median_y - cy) ** 2)

        before_distances[cow_id] = before_bin_distance
        after_distances[cow_id] = after_bin_distance

    if before_distances[cow_1] < before_distances[cow_2] and after_distances[cow_1] > after_distances[cow_2]:
        reactor = cow_1
        actor = cow_2
    elif before_distances[cow_1] > before_distances[cow_2] and after_distances[cow_1] < after_distances[cow_2]:
        reactor = cow_2
        actor = cow_1
    else:
        return None

    reactor_change = after_distances[reactor] - before_distances[reactor]
    actor_change = after_distances[actor] - before_distances[actor]
    reactor_before = before_distances[reactor]
    actor_after = after_distances[actor]

    if (
        reactor_before <= max_bin_distance
        and actor_after <= max_bin_distance
        and reactor_change >= minimum_distance_change
        and actor_change <= -minimum_distance_change
    ):
        return reactor, actor

    return None



def detect_bin_interactions_by_bin_v2(position_data: pd.DataFrame, 
                                   cow_positions: dict[str, pd.DataFrame],
                                   bin_statistics: pd.DataFrame, 
                                   bin: int, 
                                   max_bin_interaction_distance: float=2.0, 
                                   bout_interval: int=20, 
                                   cooldown: int=30,
                                   require_exchange: bool=True,
                                   exchange_window: float=23.0,
                                   max_bin_distance: float=1.0,
                                   minimum_distance_change: float=0.5,
                                   minimum_track_fixes: int=2) -> pd.DataFrame:
    """Detect feeding-bin displacement (replacement) events from raw position data.

    For a given feeding bin, scans all position fixes near the bin and identifies
    moments where one cow is immediately followed by a different cow — a proxy
    for a social displacement / replacement event.

    Parameters
    ----------
    data:
        Processed dataset; must contain a ``'positions'`` DataFrame with columns
        ``IDs``, ``Time``, ``x``, ``y``, and ``datetime``.
    bin_statistics:
        DataFrame produced by ``calculate_bin_position_statistics`` that contains
        at least ``bin``, ``centroid_x``, and ``centroid_y`` columns.
    bin:
        The bin number to analyse.
    max_bin_distance:
        Maximum Euclidean distance (metres) from the bin centroid for a position
        fix to be considered "at the bin".  Default is 1.0 m.
    replacement_criterion:
        Maximum number of seconds allowed between two consecutive fixes by
        *different* cows for the transition to count as a replacement event.
        Default is 26 s.
    require_exchange:
        Require the candidate cows to exchange their position relative to the
        bin: one cow becomes farther away while the other becomes closer.
    exchange_window:
        Number of seconds before and after the candidate timestamp used to
        compare each cow's distance to the bin.
    minimum_distance_change:
        Minimum absolute change in mean bin distance on either side of the
        candidate timestamp.
    minimum_track_fixes:
        Minimum number of position fixes for each cow before and after the
        candidate timestamp.

    Returns
    -------
    pd.DataFrame
        One row per detected replacement event with columns matching
        ``data['replacements']``:

        - ``reactor_cow``  – cow that was present first (displaced)
        - ``bin``          – bin number (int32)
        - ``time``         – datetime of the first fix (datetime64[us, UTC])
        - ``actor_cow``    – cow that arrived next (displacer)
        - ``bout_interval``– elapsed seconds between the two fixes (float64)
    """

    # --- 1. Get bin centroid and filter to positions within max_bin_distance ---
    bin_row = bin_statistics.loc[bin_statistics['bin'] == bin]
    if bin_row.empty or pd.isna(bin_row.iloc[0]['centroid_x']) or pd.isna(bin_row.iloc[0]['centroid_y']):
        return pd.DataFrame(columns=['repl_id', 'reactor_cow', 'bin', 'time', 'actor_cow', 'bout_interval'])

    cx = float(bin_row.iloc[0]['centroid_x'])
    cy = float(bin_row.iloc[0]['centroid_y'])

    x = position_data['x'].to_numpy()
    y = position_data['y'].to_numpy()

    dist_squared = (x - cx)**2 + (y - cy)**2

    nearby = position_data.loc[
        dist_squared <= max_bin_interaction_distance**2
    ]

    if nearby.empty:
        return pd.DataFrame(columns=['repl_id', 'reactor_cow', 'bin', 'time', 'actor_cow', 'bout_interval'])

    nearby_times = nearby['Time'].to_numpy()
    nearby_ids = nearby['IDs'].to_numpy()
    nearby_datetimes = nearby['datetime'].to_numpy()

    # --- 3-5. Scan for replacement events with pair-specific cooldown ---
    bin_interactions = []
    cooldown_until = {}  # Tracks cooldown separately for each cow pair

    

    i = 0

    while i < len(nearby) - 1:
        time = float(nearby_times[i])
        datetime = nearby_datetimes[i]

        #If there is only one cow close to the bin at that timepoint, skip to the next one
        if time != float(nearby_times[i+1]):
            i += 1
            continue

        cows = []
        while (i < len(nearby) and float(nearby_times[i]) == time):
            cow_i = str(nearby_ids[i])
            cows.append(cow_i)
            i+=1

        # Remove duplicates in case a cow has several fixes on the same timestamp. Perserves the order
        cows = list(dict.fromkeys(cows))

        #Iterate through every pair of cows
        for u in range(len(cows)):
            for v in range(u+1, len(cows)):
                cow_u = cows[u]
                cow_v = cows[v]
                cow_pair = tuple(sorted((cow_u, cow_v)))

                # skip if this pair is still within its cooldown
                if time < cooldown_until.get(cow_pair, -np.inf):
                    continue

                if require_exchange:
                    roles = _exchange_roles_v2(
                        cow_positions=cow_positions,
                        cow_1=cow_u,
                        cow_2=cow_v,
                        cx=cx,
                        cy=cy,
                        event_time=time,
                        bout_interval=bout_interval,
                        exchange_window=exchange_window,
                        max_bin_distance=max_bin_distance,
                        minimum_distance_change=minimum_distance_change,
                        minimum_track_fixes=minimum_track_fixes,
                    )
                    if roles is None:
                        continue
                    reactor, actor = roles
                else:
                    reactor = cow_u
                    actor = cow_v

                bin_interactions.append({
                    'repl_id': '',
                    'reactor_cow': reactor,
                    'bin': bin,
                    'time': datetime,
                    'actor_cow': actor,
                    'bout_interval': bout_interval,
                })

                # Apply 60-second cooldown only to this cow pair
                cooldown_until[cow_pair] = time + cooldown

    if not bin_interactions:
        return pd.DataFrame(columns=['repl_id', 'reactor_cow', 'bin', 'time', 'actor_cow', 'bout_interval'])

    result = pd.DataFrame(bin_interactions)
    result['repl_id'] = result['repl_id'].astype('string')
    result['bin'] = result['bin'].astype('int32')
    result['bout_interval'] = result['bout_interval'].astype('float64')
    result['time'] = pd.to_datetime(result['time'], utc=True).astype('datetime64[us, UTC]')
    result['reactor_cow'] = result['reactor_cow'].astype('string')
    result['actor_cow'] = result['actor_cow'].astype('string')

    return result

def detect_bin_interactions_v2(
    positions: pd.DataFrame,
    bin_statistics: pd.DataFrame,
    bins: list[int] | range,
    max_bin_interaction_distance: float = 2.0,
    bout_interval: int = 20,
    cooldown: int = 30,
    require_exchange: bool = True,
    exchange_window: float = 23.0,
    max_bin_distance: float=1.0,
    minimum_distance_change: float = 0.5,
    minimum_track_fixes: int = 2,
) -> pd.DataFrame:
    """Detect feeding-bin displacement (replacement) events from raw position data.

    For a given feeding bin, scans all position fixes near the bin and identifies
    moments where one cow is immediately followed by a different cow — a proxy
    for a social displacement / replacement event.

    Parameters
    ----------
    data:
        Processed dataset; must contain a ``'positions'`` DataFrame with columns
        ``IDs``, ``Time``, ``x``, ``y``, and ``datetime``.
    bin_statistics:
        DataFrame produced by ``calculate_bin_position_statistics`` that contains
        at least ``bin``, ``centroid_x``, and ``centroid_y`` columns.
    bin:
        The bin number to analyse.
    max_bin_distance:
        Maximum Euclidean distance (metres) from the bin centroid for a position
        fix to be considered "at the bin".  Default is 1.0 m.
    replacement_criterion:
        Maximum number of seconds allowed between two consecutive fixes by
        *different* cows for the transition to count as a replacement event.
        Default is 26 s.
    require_exchange:
        Require one cow to move farther from the bin and the other cow closer
        over the exchange window.
    exchange_window:
        Number of seconds before and after a candidate used to compare bin
        distances.
    minimum_distance_change:
        Minimum absolute mean-distance change required for both cows.
    minimum_track_fixes:
        Minimum number of position fixes before and after the candidate time
        required for each cow.

    Returns
    -------
    pd.DataFrame
        One row per detected replacement event with columns matching
        ``data['replacements']``:

        - ``reactor_cow``  – cow that was present first (displaced)
        - ``bin``          – bin number (int32)
        - ``time``         – datetime of the first fix (datetime64[us, UTC])
        - ``actor_cow``    – cow that arrived next (displacer)
        - ``bout_interval``– elapsed seconds between the two fixes (float64)
    """

    position_data = positions.copy()
    position_data['IDs'] = position_data['IDs'].astype(str)
    position_data['Time'] = pd.to_numeric(position_data['Time'], errors='coerce')
    position_data['datetime'] = pd.to_datetime(
        position_data['datetime'],
        utc=True,
        errors='coerce',
    )
    position_data = position_data.dropna(subset=['IDs', 'Time', 'datetime', 'x', 'y'])
    position_data = position_data.sort_values(
        ['Time'],
        kind='stable',
    )

    cow_positions = {}
    for cow_id, group in position_data.groupby('IDs', sort=False):

        group = group

        cow_positions[cow_id] = {
            'times': group['Time'].astype('int64').to_numpy(),
            'x': group['x'].to_numpy(),
            'y': group['y'].to_numpy(),
        } 
    

    bin_interactions = []
    for bin in bins:
        bin_interactions.append(
            detect_bin_interactions_by_bin_v2(
                position_data=position_data,
                cow_positions=cow_positions,
                bin_statistics=bin_statistics,
                bin=bin,
                max_bin_interaction_distance=max_bin_interaction_distance,
                bout_interval=bout_interval,
                cooldown=cooldown,
                require_exchange=require_exchange,
                exchange_window=exchange_window,
                max_bin_distance=max_bin_distance,
                minimum_distance_change=minimum_distance_change,
                minimum_track_fixes=minimum_track_fixes,
            )
        )

    if not bin_interactions:
        return pd.DataFrame(columns=[
            'repl_id',
            'reactor_cow',
            'bin',
            'time',
            'actor_cow',
            'bout_interval'
        ])
    output = pd.concat(bin_interactions)
    return output


def _exchange_roles(
    cow_tracks: dict[str, tuple[np.ndarray, np.ndarray]],
    cow_1: str,
    cow_2: str,
    time: float,
    bout_interval: float,
    exchange_window: float,
    minimum_distance_change: float,
    minimum_track_fixes: int,
) -> tuple[str, str] | None:
    """Identify the departing and approaching cow in a candidate event."""
    before_start = time - exchange_window
    before_end = time
    after_start = time + bout_interval
    after_end = time + bout_interval + exchange_window

    distance_changes: dict[str, float] = {}
    before_distances: dict[str, float] = {}

    for cow_id in (cow_1, cow_2):
        track = cow_tracks.get(cow_id)
        if track is None:
            return None

        track_times, distance_prefix = track

        before_left = int(np.searchsorted(track_times, before_start, side='left'))
        before_right = int(np.searchsorted(track_times, before_end, side='right'))
        after_left = int(np.searchsorted(track_times, after_start, side='left'))
        after_right = int(np.searchsorted(track_times, after_end, side='right')) 

        before_count = before_right - before_left
        after_count = after_right - after_left
        if (
            before_count < minimum_track_fixes
            or after_count < minimum_track_fixes
        ):
            return None

        before_sum = distance_prefix[before_right] - distance_prefix[before_left]
        after_sum = distance_prefix[after_right] - distance_prefix[after_left]
        before_mean = float(before_sum / before_count)
        after_mean = float(after_sum / after_count)
        distance_changes[cow_id] = after_mean - before_mean
        before_distances[cow_id] = before_mean

    cow_1_before = before_distances[cow_1]
    cow_2_before = before_distances[cow_2]

    if cow_1_before <= cow_2_before:
        reactor = cow_1
        actor = cow_2
    else:
        reactor = cow_2
        actor = cow_1

    reactor_change = distance_changes[reactor]
    actor_change = distance_changes[actor]

    if (
        reactor_change >= minimum_distance_change
        and actor_change <= -minimum_distance_change
    ):
        return reactor, actor

    return None


def detect_bin_interactions_by_bin(positions: pd.DataFrame, 
                                   bin_statistics: pd.DataFrame, 
                                   bin: int, max_bin_distance: float=1.0, 
                                   bout_interval: int=20, 
                                   cooldown: int=30,
                                   require_exchange: bool=True,
                                   exchange_window: float=23.0,
                                   minimum_distance_change: float=0.5,
                                   minimum_track_fixes: int=2) -> pd.DataFrame:
    """Detect feeding-bin displacement (replacement) events from raw position data.

    For a given feeding bin, scans all position fixes near the bin and identifies
    moments where one cow is immediately followed by a different cow — a proxy
    for a social displacement / replacement event.

    Parameters
    ----------
    data:
        Processed dataset; must contain a ``'positions'`` DataFrame with columns
        ``IDs``, ``Time``, ``x``, ``y``, and ``datetime``.
    bin_statistics:
        DataFrame produced by ``calculate_bin_position_statistics`` that contains
        at least ``bin``, ``centroid_x``, and ``centroid_y`` columns.
    bin:
        The bin number to analyse.
    max_bin_distance:
        Maximum Euclidean distance (metres) from the bin centroid for a position
        fix to be considered "at the bin".  Default is 1.0 m.
    replacement_criterion:
        Maximum number of seconds allowed between two consecutive fixes by
        *different* cows for the transition to count as a replacement event.
        Default is 26 s.
    require_exchange:
        Require the candidate cows to exchange their position relative to the
        bin: one cow becomes farther away while the other becomes closer.
    exchange_window:
        Number of seconds before and after the candidate timestamp used to
        compare each cow's distance to the bin.
    minimum_distance_change:
        Minimum absolute change in mean bin distance on either side of the
        candidate timestamp.
    minimum_track_fixes:
        Minimum number of position fixes for each cow before and after the
        candidate timestamp.

    Returns
    -------
    pd.DataFrame
        One row per detected replacement event with columns matching
        ``data['replacements']``:

        - ``reactor_cow``  – cow that was present first (displaced)
        - ``bin``          – bin number (int32)
        - ``time``         – datetime of the first fix (datetime64[us, UTC])
        - ``actor_cow``    – cow that arrived next (displacer)
        - ``bout_interval``– elapsed seconds between the two fixes (float64)
    """

    # --- 1. Get bin centroid and filter to positions within max_bin_distance ---
    bin_row = bin_statistics.loc[bin_statistics['bin'] == bin]
    if bin_row.empty or pd.isna(bin_row.iloc[0]['centroid_x']):
        return pd.DataFrame(columns=['reactor_cow', 'bin', 'time', 'actor_cow', 'bout_interval'])

    cx = float(bin_row.iloc[0]['centroid_x'])
    cy = float(bin_row.iloc[0]['centroid_y'])

    dist = np.sqrt((positions['x'] - cx) ** 2 + (positions['y'] - cy) ** 2)
    nearby = positions.loc[dist <= max_bin_distance].copy()

    if nearby.empty:
        return pd.DataFrame(columns=['reactor_cow', 'bin', 'time', 'actor_cow', 'bout_interval'])

    # --- 2. Sort by time ---
    nearby = nearby.sort_values('Time').reset_index(drop=True)
    # --- 3-5. Scan for replacement events with pair-specific cooldown ---
    bin_interactions = []
    cooldown_until = {}  # Tracks cooldown separately for each cow pair
    position_data = positions.copy()
    position_data['IDs'] = position_data['IDs'].astype(str)
    position_data['Time'] = pd.to_numeric(position_data['Time'], errors='coerce')
    position_data['datetime'] = pd.to_datetime(
        position_data['datetime'],
        utc=True,
        errors='coerce',
    )
    position_data = position_data.dropna(
        subset=['IDs', 'Time', 'datetime', 'x', 'y']
    )

    position_data['bin_distance'] = np.sqrt(
        (position_data['x'] - cx) ** 2
        + (position_data['y'] - cy) ** 2
    )

    cow_tracks: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if require_exchange:
        for cow_id, cow_positions in position_data.groupby('IDs', sort=False):
            cow_positions = cow_positions.sort_values('Time')
            track_times = cow_positions['Time'].to_numpy(dtype=float)
            track_distances = cow_positions['bin_distance'].to_numpy(dtype=float)
            prefix = np.empty(len(track_distances) + 1, dtype=float)
            prefix[0] = 0.0
            np.cumsum(track_distances, out=prefix[1:])
            cow_tracks[str(cow_id)] = (track_times, prefix)

    i = 0

    while i < len(nearby) - 1:
        time = float(nearby.at[i, 'Time'])
        datetime = nearby.at[i, 'datetime']

        #If there is only one cow close to the bin at that timepoint, skip to the next one
        if time != float(nearby.at[i + 1, 'Time']):
            i += 1
            continue

        cows = []
        while (i < len(nearby) and float(nearby.at[i, 'Time']) == time):
            cow_i = str(nearby.at[i, 'IDs'])
            cows.append(cow_i)
            i+=1

        #Iterate through every pair of cows
        for u in range(len(cows)):
            for v in range(u+1, len(cows)):
                cow_u = cows[u]
                cow_v = cows[v]
                cow_pair = tuple(sorted((cow_u, cow_v)))

                # skip if this pair is still within its cooldown
                if time < cooldown_until.get(cow_pair, -np.inf):
                    continue

                if require_exchange:
                    roles = _exchange_roles(
                        cow_tracks=cow_tracks,
                        cow_1=cow_u,
                        cow_2=cow_v,
                        time=time,
                        bout_interval=bout_interval,
                        exchange_window=exchange_window,
                        minimum_distance_change=minimum_distance_change,
                        minimum_track_fixes=minimum_track_fixes,
                    )
                    if roles is None:
                        continue
                    reactor, actor = roles
                else:
                    reactor = cow_u
                    actor = cow_v

                bin_interactions.append({
                    'repl_id': '',
                    'reactor_cow': reactor,
                    'bin': bin,
                    'time': datetime,
                    'actor_cow': actor,
                    'bout_interval': bout_interval,
                })

                # Apply 60-second cooldown only to this cow pair
                cooldown_until[cow_pair] = time + cooldown

    if not bin_interactions:
        return pd.DataFrame(columns=['repl_id', 'reactor_cow', 'bin', 'time', 'actor_cow', 'bout_interval'])

    result = pd.DataFrame(bin_interactions)
    result['repl_id'] = result['repl_id'].astype('string')
    result['bin'] = result['bin'].astype('int32')
    result['bout_interval'] = result['bout_interval'].astype('float64')
    result['time'] = pd.to_datetime(result['time'], utc=True).astype('datetime64[us, UTC]')
    result['reactor_cow'] = result['reactor_cow'].astype('string')
    result['actor_cow'] = result['actor_cow'].astype('string')

    return result

def detect_bin_interactions(
    positions: pd.DataFrame,
    bin_statistics: pd.DataFrame,
    bins: list[int] | range,
    max_bin_distance: float = 1.0,
    bout_interval: int = 20,
    cooldown: int = 30,
    require_exchange: bool = True,
    exchange_window: float = 23.0,
    minimum_distance_change: float = 0.5,
    minimum_track_fixes: int = 2,
) -> pd.DataFrame:
    """Detect feeding-bin displacement (replacement) events from raw position data.

    For a given feeding bin, scans all position fixes near the bin and identifies
    moments where one cow is immediately followed by a different cow — a proxy
    for a social displacement / replacement event.

    Parameters
    ----------
    data:
        Processed dataset; must contain a ``'positions'`` DataFrame with columns
        ``IDs``, ``Time``, ``x``, ``y``, and ``datetime``.
    bin_statistics:
        DataFrame produced by ``calculate_bin_position_statistics`` that contains
        at least ``bin``, ``centroid_x``, and ``centroid_y`` columns.
    bin:
        The bin number to analyse.
    max_bin_distance:
        Maximum Euclidean distance (metres) from the bin centroid for a position
        fix to be considered "at the bin".  Default is 1.0 m.
    replacement_criterion:
        Maximum number of seconds allowed between two consecutive fixes by
        *different* cows for the transition to count as a replacement event.
        Default is 26 s.
    require_exchange:
        Require one cow to move farther from the bin and the other cow closer
        over the exchange window.
    exchange_window:
        Number of seconds before and after a candidate used to compare bin
        distances.
    minimum_distance_change:
        Minimum absolute mean-distance change required for both cows.
    minimum_track_fixes:
        Minimum number of position fixes before and after the candidate time
        required for each cow.

    Returns
    -------
    pd.DataFrame
        One row per detected replacement event with columns matching
        ``data['replacements']``:

        - ``reactor_cow``  – cow that was present first (displaced)
        - ``bin``          – bin number (int32)
        - ``time``         – datetime of the first fix (datetime64[us, UTC])
        - ``actor_cow``    – cow that arrived next (displacer)
        - ``bout_interval``– elapsed seconds between the two fixes (float64)
    """

    bin_interactions = []
    for bin in bins:
        bin_interactions.append(
            detect_bin_interactions_by_bin(
                positions,
                bin_statistics,
                bin,
                max_bin_distance,
                bout_interval,
                cooldown,
                require_exchange,
                exchange_window,
                minimum_distance_change,
                minimum_track_fixes,
            )
        )

    output = pd.concat(bin_interactions)
    return output
    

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


def detect_bin_interactions_optimized_v2(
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
