import hashlib
import pathlib

import numpy as np
import pandas as pd
from source_io import fetch

SOURCE_URL = 'https://data.cityofchicago.org/api/v3/views/jqe8-8r6s/export.csv?accessType=DOWNLOAD'
SOURCE_NAME = 'chicago_wnv_mosquito_test_results.csv'
TARGET = 'wnv_positive'
TIME_COL = 'week_start'
ID_COL = 'trap_week_id'

SOURCE_COLUMNS = [
    'SEASON YEAR', 'WEEK', 'WEEK_START', 'WEEK_END', 'TEST ID', 'BLOCK', 'TRAP',
    'TRAP_TYPE', 'TEST DATE', 'NUMBER OF MOSQUITOES', 'RESULT', 'SPECIES',
    'COMMUNITY AREA NUMBER', 'COMMUNITY AREA NAME', 'WARD', 'ZIP CODE',
    'LATITUDE', 'LONGITUDE', 'LOCATION',
]

SPECIES_GROUPS = [
    ('pipiens_restuans', 'species_share_pipiens_restuans'),
    ('restuans', 'species_share_restuans'),
    ('pipiens', 'species_share_pipiens'),
    ('territans', 'species_share_territans'),
    ('other', 'species_share_other'),
]
FEATURE_COLUMNS = [
    'trap_type',
    'species_share_pipiens_restuans',
    'species_share_restuans',
    'species_share_pipiens',
    'species_share_territans',
    'species_share_other',
    'total_culex_mosquitoes',
    'n_pools',
    'week',
    'season_year',
    'community_area',
    'latitude',
    'longitude',
    'prior_4wk_trap_positive_rate',
    'prior_4wk_community_positive_rate',
]
OUT_COLUMNS = [ID_COL, TIME_COL] + FEATURE_COLUMNS + [TARGET]
GROUP_KEY = 'group_key'


def _truncate(text, limit=4000):
    text = str(text)
    if len(text) <= limit:
        return text
    return text[:limit - 3] + '...'


def _field_error(observed_headers, missing, source_member):
    return _truncate(
        'Required source field check failed. '
        'Selected source member: ' + str(source_member) + '. '
        'Observed headers: ' + str(observed_headers) + '. '
        'Missing names: ' + str(missing) + '. '
        'The build requires the exact Chicago Data Portal export column names.'
    )


def _species_group_value(value):
    value = str(value).strip().upper()
    if value == 'CULEX PIPIENS/RESTUANS':
        return 'pipiens_restuans'
    if value == 'CULEX RESTUANS':
        return 'restuans'
    if value == 'CULEX PIPIENS':
        return 'pipiens'
    if value == 'CULEX TERRITANS':
        return 'territans'
    return 'other'


def _split_for(value):
    if pd.isna(value):
        return None
    if pd.Timestamp('2007-05-20') <= value < pd.Timestamp('2017-11-01'):
        return 'train'
    if pd.Timestamp('2018-06-01') <= value < pd.Timestamp('2020-11-01'):
        return 'eval'
    if pd.Timestamp('2021-06-01') <= value < pd.Timestamp('2026-10-04'):
        return 'holdout'
    return None


def _history_rate(frame, group_col):
    result = pd.Series(np.nan, index=frame.index, dtype='float64')
    if group_col not in frame.columns:
        return result
    for key, group in frame.groupby(group_col, dropna=False, sort=False):
        if pd.isna(key) or str(key) == '':
            continue
        group = group.sort_values([TIME_COL, ID_COL])
        history = []
        for idx, row in group.iterrows():
            current_start = row[TIME_COL]
            if pd.isna(current_start):
                continue
            cutoff = current_start - pd.Timedelta(days=28)
            history = [h for h in history if h[TIME_COL] >= cutoff]
            eligible = [
                h for h in history
                if h['split'] == 'train'
                and pd.notna(h['label_available_date'])
                and h['label_available_date'] < current_start
            ]
            total = sum(float(h['n_pools']) for h in eligible)
            positives = sum(float(h['positive_pools']) for h in eligible)
            if total > 0:
                result.at[idx] = positives / total
            history.append(row)
    return result


def build(output: pathlib.Path, cache: pathlib.Path):
    output = pathlib.Path(output)
    cache = pathlib.Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)

    checks = []

    def add_check(name, observed, expected, passed, kind=None):
        item = {
            'check': str(name),
            'observed': str(observed),
            'expected': str(expected),
            'passed': bool(passed),
        }
        if kind is not None:
            item['kind'] = str(kind)
        checks.append(item)
        if not passed:
            raise AssertionError(_truncate(
                'Check failed: ' + str(name) + '. '
                'Observed: ' + str(observed) + '. '
                'Expected: ' + str(expected) + '.'
            ))
        return item

    src = fetch(SOURCE_URL, cache, SOURCE_NAME)
    df = pd.read_csv(src, dtype=str, keep_default_na=False, na_values=[''])
    df.columns = [str(c).strip() for c in df.columns]
    observed_headers = [str(c) for c in df.columns]
    missing = [c for c in SOURCE_COLUMNS if c not in observed_headers]
    if missing:
        checks.append({
            'check': 'source field names',
            'observed': str(observed_headers),
            'expected': str(SOURCE_COLUMNS),
            'passed': False,
        })
        raise AssertionError(_field_error(observed_headers, missing, src))
    add_check(
        'source field names',
        str(observed_headers),
        str(SOURCE_COLUMNS),
        len(missing) == 0,
    )
    add_check(
        'source row count',
        str(len(df)),
        'publisher export contains pool-level rows',
        len(df) > 0,
    )

    season_year = pd.to_numeric(df['SEASON YEAR'], errors='coerce').astype('Int64')
    week = pd.to_numeric(df['WEEK'], errors='coerce').astype('Int64')
    week_start = pd.to_datetime(df['WEEK_START'], errors='coerce').dt.normalize()
    week_end = pd.to_datetime(df['WEEK_END'], errors='coerce').dt.normalize()
    test_date = pd.to_datetime(df['TEST DATE'], errors='coerce').dt.normalize()
    n_mosq = pd.to_numeric(df['NUMBER OF MOSQUITOES'], errors='coerce')
    result_raw = df['RESULT'].fillna('').astype(str).str.strip()
    result_norm = result_raw.str.lower().replace({
        'pos': 'positive',
        'positive': 'positive',
        'neg': 'negative',
        'negative': 'negative',
    })
    species_norm = df['SPECIES'].fillna('').astype(str).str.strip().str.upper()
    trap = df['TRAP'].fillna('').astype(str).str.strip()
    trap_type = df['TRAP_TYPE'].fillna('').astype(str).str.strip().str.upper()
    community_area = pd.to_numeric(df['COMMUNITY AREA NUMBER'], errors='coerce').astype('Int64')
    community_name = df['COMMUNITY AREA NAME'].fillna('').astype(str).str.strip()
    latitude = pd.to_numeric(df['LATITUDE'], errors='coerce')
    longitude = pd.to_numeric(df['LONGITUDE'], errors='coerce')
    is_culex = species_norm.str.contains('CULEX', regex=False, na=False)

    work = pd.DataFrame({
        'season_year': season_year,
        'week': week,
        'week_start': week_start,
        'week_end': week_end,
        'trap': trap,
        'trap_type': trap_type,
        'test_date': test_date,
        'n_mosq': n_mosq,
        'result_raw': result_raw,
        'result_norm': result_norm,
        'species_norm': species_norm,
        'is_culex': is_culex,
        'community_area': community_area,
        'community_name': community_name,
        'latitude': latitude,
        'longitude': longitude,
    })

    positive_source = int((work['result_norm'] == 'positive').sum())
    negative_source = int((work['result_norm'] == 'negative').sum())
    add_check(
        'source RESULT examples',
        'positive pools ' + str(positive_source) + '; negative pools ' + str(negative_source),
        'publisher documents both positive and negative RESULT values',
        positive_source > 0 and negative_source > 0,
    )
    source_species = sorted([s for s in work['species_norm'].unique() if str(s) != ''])
    add_check(
        'source SPECIES examples',
        str(source_species[:20]),
        'publisher documents Culex species labels, including UNSPECIFIED CULEX where present',
        any('CULEX' in str(s) for s in source_species),
    )

    zero_count = int((work['n_mosq'].isna() | (work['n_mosq'] <= 0)).sum())
    tested = work[work['n_mosq'].notna() & (work['n_mosq'] > 0)].copy()

    complete_key = (
        tested['trap'].ne('')
        & tested['season_year'].notna()
        & tested['week'].notna()
        & tested['week_start'].notna()
    )
    missing_key_count = int((~complete_key).sum())
    eligible_pools = tested[complete_key].copy()
    eligible_pools = eligible_pools[
        eligible_pools['season_year'].between(2007, 2026)
        & eligible_pools['week'].between(19, 40)
    ].copy()

    add_check(
        'tested pool population',
        'rows ' + str(len(eligible_pools)),
        'at least one tested pool after source filters',
        len(eligible_pools) > 0,
    )
    add_check(
        'zero-mosquito filtering',
        'source zero-or-missing rows ' + str(zero_count) + '; included minimum mosquitoes ' + str(float(eligible_pools['n_mosq'].min())),
        'included tested pools have positive mosquito counts',
        bool((eligible_pools['n_mosq'] > 0).all()),
    )

    key_cols = [
        'season_year', 'week', 'week_start', 'week_end', 'trap', 'trap_type',
        'community_area', 'community_name', 'latitude', 'longitude',
    ]
    key_frame = eligible_pools[key_cols].copy()
    for col in key_cols:
        key_frame[col] = key_frame[col].apply(lambda v: '' if pd.isna(v) else str(v))
    eligible_pools[GROUP_KEY] = key_frame.agg('|'.join, axis=1)

    non_culex_pool_count = int((~eligible_pools['is_culex']).sum())
    group_has_culex = eligible_pools.groupby(GROUP_KEY, sort=False)['is_culex'].any()
    only_non_culex_groups = int((~group_has_culex).sum())
    culex_pools = eligible_pools[eligible_pools['is_culex']].copy()

    source_unspecified = int((work['species_norm'] == 'UNSPECIFIED CULEX').sum())
    eligible_unspecified = int((eligible_pools['species_norm'] == 'UNSPECIFIED CULEX').sum())
    culex_unspecified = int((culex_pools['species_norm'] == 'UNSPECIFIED CULEX').sum())
    add_check(
        'UNSPECIFIED CULEX classification',
        'source rows ' + str(source_unspecified) + '; eligible rows ' + str(eligible_unspecified) + '; retained by Culex filter ' + str(culex_unspecified),
        'UNSPECIFIED CULEX is a Culex label and every eligible row is retained by the Culex filter',
        eligible_unspecified == culex_unspecified,
    )
    add_check(
        'Culex pool population',
        'eligible pool rows ' + str(len(eligible_pools)) + '; Culex pool rows ' + str(len(culex_pools)) + '; non-Culex pool rows ' + str(non_culex_pool_count) + '; trap-week groups with no Culex pools ' + str(only_non_culex_groups),
        'at least one tested Culex pool remains after pool-level species filtering',
        len(culex_pools) > 0,
    )

    group_flags = culex_pools.groupby(GROUP_KEY, sort=False).agg(
        all_valid_result=('result_norm', lambda s: bool(s.isin(['positive', 'negative']).all())),
    )
    valid_keys = group_flags.index[group_flags['all_valid_result']]
    invalid_result_groups = int((~group_flags['all_valid_result']).sum())
    pools = culex_pools[culex_pools[GROUP_KEY].isin(valid_keys)].copy()

    add_check(
        'valid trap-week population',
        'groups ' + str(len(valid_keys)),
        'at least one valid trap-week',
        len(valid_keys) > 0,
    )
    included_results = sorted([str(s) for s in pools['result_norm'].unique()])
    add_check(
        'invalid-result filtering',
        'trap-week groups excluded with invalid Culex result ' + str(invalid_result_groups) + '; included results ' + str(included_results),
        'included trap-weeks have only positive or negative Culex pool results',
        set(included_results).issubset({'positive', 'negative'}),
    )
    included_species = sorted([str(s) for s in pools['species_norm'].unique()])
    add_check(
        'non-Culex pool filtering',
        'non-Culex pool rows dropped ' + str(non_culex_pool_count) + '; trap-week groups with no Culex pools excluded ' + str(only_non_culex_groups) + '; included species ' + str(included_species),
        'non-Culex pools are dropped at pool level; included pools are all Culex, with UNSPECIFIED CULEX retained and assigned to species_share_other',
        len(included_species) > 0 and all('CULEX' in s for s in included_species),
    )

    pools['species_group'] = pools['species_norm'].apply(_species_group_value)
    pools['is_positive'] = pools['result_norm'].eq('positive')

    unspecified_buckets = sorted(pools.loc[pools['species_norm'] == 'UNSPECIFIED CULEX', 'species_group'].unique())
    add_check(
        'UNSPECIFIED CULEX species bucket',
        str([str(v) for v in unspecified_buckets]),
        'the source label UNSPECIFIED CULEX maps to the other Culex species share',
        set([str(v) for v in unspecified_buckets]).issubset({'other'}),
    )

    agg = pools.groupby(GROUP_KEY, sort=False).agg(
        season_year=('season_year', 'first'),
        week=('week', 'first'),
        week_start=('week_start', 'first'),
        week_end=('week_end', 'first'),
        trap=('trap', 'first'),
        trap_type=('trap_type', 'first'),
        community_area=('community_area', 'first'),
        community_name=('community_name', 'first'),
        latitude=('latitude', 'first'),
        longitude=('longitude', 'first'),
        n_pools=('result_norm', 'size'),
        positive_pools=('is_positive', 'sum'),
        total_culex_mosquitoes=('n_mosq', 'sum'),
        label_available_date=('test_date', 'max'),
    )

    sp_counts = pools.groupby([GROUP_KEY, 'species_group']).size().unstack(fill_value=0)
    pool_counts = agg['n_pools'].astype('float64')
    for species_group, column in SPECIES_GROUPS:
        if species_group not in sp_counts.columns:
            sp_counts[species_group] = 0
        counts = sp_counts[species_group].reindex(agg.index).fillna(0).astype('float64')
        agg[column] = counts / pool_counts

    agg.index.name = GROUP_KEY
    agg = agg.reset_index()
    add_check(
        'trap-week aggregation key present',
        'columns contain key: ' + str(GROUP_KEY in agg.columns) + '; rows ' + str(len(agg)),
        'aggregated frame carries the trap-week key after grouping',
        bool(GROUP_KEY in agg.columns and len(agg) > 0),
    )

    agg[TARGET] = (agg['positive_pools'] > 0).astype(int)
    agg['season_year'] = agg['season_year'].astype(int)
    agg['week'] = agg['week'].astype(int)
    agg['n_pools'] = agg['n_pools'].astype(int)
    agg['total_culex_mosquitoes'] = agg['total_culex_mosquitoes'].astype(int)
    agg['positive_pools'] = agg['positive_pools'].astype(int)
    agg['community_area'] = agg['community_area'].astype('Int64')

    agg[ID_COL] = 'tw_' + agg[GROUP_KEY].astype(str).apply(
        lambda s: hashlib.sha1(str(s).encode('utf-8')).hexdigest()[:20]
    )
    agg['split'] = agg['week_start'].apply(_split_for)
    agg = agg[agg['split'].notna()].copy()
    agg = agg.sort_values([TIME_COL, ID_COL]).reset_index(drop=True)

    add_check(
        'split population',
        'rows ' + str(len(agg)),
        'at least one row in train, eval or holdout',
        len(agg) > 0,
    )

    agg['prior_4wk_trap_positive_rate'] = _history_rate(agg, 'trap')
    agg['prior_4wk_community_positive_rate'] = _history_rate(agg, 'community_area')

    add_check(
        'included MMWR weeks',
        'min ' + str(int(agg['week'].min())) + '; max ' + str(int(agg['week'].max())),
        'weeks 19 through 40',
        bool(agg['week'].ge(19).all() and agg['week'].le(40).all()),
    )
    add_check(
        'included season years',
        'min ' + str(int(agg['season_year'].min())) + '; max ' + str(int(agg['season_year'].max())),
        'season years 2007 through 2026',
        bool(agg['season_year'].ge(2007).all() and agg['season_year'].le(2026).all()),
    )
    add_check(
        'included trap-week key completeness',
        'empty trap ' + str(int(agg['trap'].eq('').sum())) + '; missing week start ' + str(int(agg['week_start'].isna().sum())) + '; source rows excluded for incomplete key ' + str(missing_key_count),
        'included trap-weeks have trap, season, week and week start',
        bool(agg['trap'].ne('').all() and agg['week_start'].notna().all()),
    )
    dup_count = int(agg[ID_COL].duplicated().sum())
    add_check(
        'trap-week ID uniqueness',
        'duplicate IDs ' + str(dup_count),
        'zero duplicate IDs',
        dup_count == 0,
    )
    target_values = sorted([int(v) for v in agg[TARGET].unique()])
    add_check(
        'target values',
        str(target_values),
        'binary 0 and 1',
        set(target_values).issubset({0, 1}) and len(target_values) > 0,
    )

    share_columns = [column for _, column in SPECIES_GROUPS]
    share_sums = agg[share_columns].sum(axis=1)
    max_dev = float((share_sums - 1.0).abs().max())
    add_check(
        'species share unit frame',
        'max absolute deviation from one ' + format(max_dev, '.12g'),
        'shares are pool-count proportions and sum to one per trap-week',
        max_dev <= 1e-9,
        kind='unit',
    )
    add_check(
        'pool count unit frame',
        'minimum pools ' + str(int(agg['n_pools'].min())) + '; minimum mosquitoes ' + str(int(agg['total_culex_mosquitoes'].min())),
        'n_pools is a positive count and total mosquitoes is at least the pool count',
        bool(agg['n_pools'].gt(0).all() and (agg['total_culex_mosquitoes'] >= agg['n_pools']).all()),
        kind='unit',
    )
    lat_values = agg['latitude'].dropna()
    lon_values = agg['longitude'].dropna()
    lat_min = float(lat_values.min()) if len(lat_values) else None
    lat_max = float(lat_values.max()) if len(lat_values) else None
    lon_min = float(lon_values.min()) if len(lon_values) else None
    lon_max = float(lon_values.max()) if len(lon_values) else None
    add_check(
        'coordinate unit frame',
        'latitude range ' + str(lat_min) + ' to ' + str(lat_max) + '; longitude range ' + str(lon_min) + ' to ' + str(lon_max),
        'latitude within -90 to 90 and longitude within -180 to 180 decimal degrees',
        bool(len(lat_values) > 0 and len(lon_values) > 0 and lat_values.between(-90, 90).all() and lon_values.between(-180, 180).all()),
        kind='unit',
    )

    for rate_col in ['prior_4wk_trap_positive_rate', 'prior_4wk_community_positive_rate']:
        values = agg[rate_col].dropna()
        min_value = float(values.min()) if len(values) else None
        max_value = float(values.max()) if len(values) else None
        add_check(
            rate_col + ' unit range',
            'non-null ' + str(int(len(values))) + '; min ' + str(min_value) + '; max ' + str(max_value),
            'proportion between zero and one',
            bool(len(values) > 0 and min_value >= 0.0 and max_value <= 1.0),
            kind='unit',
        )

    trap_rate_counts = agg.groupby('split')['prior_4wk_trap_positive_rate'].apply(lambda s: int(s.notna().sum())).to_dict()
    community_rate_counts = agg.groupby('split')['prior_4wk_community_positive_rate'].apply(lambda s: int(s.notna().sum())).to_dict()
    add_check(
        'prior trap rate coverage',
        str(trap_rate_counts),
        'training rows have causal prior rates; eval and holdout are null where no eligible training label exists',
        int(trap_rate_counts.get('train', 0)) > 0,
    )
    add_check(
        'prior community rate coverage',
        str(community_rate_counts),
        'training rows have causal prior rates; eval and holdout are null where no eligible training label exists',
        int(community_rate_counts.get('train', 0)) > 0,
    )

    split_counts = agg['split'].value_counts().to_dict()
    add_check(
        'split row counts',
        str(split_counts),
        'train, eval and holdout each nonempty',
        all(int(split_counts.get(name, 0)) > 0 for name in ['train', 'eval', 'holdout']),
    )

    out = agg[OUT_COLUMNS].copy()
    out[TIME_COL] = out[TIME_COL].dt.strftime('%Y-%m-%d')
    for col in ['season_year', 'week', 'n_pools', 'total_culex_mosquitoes', TARGET]:
        out[col] = out[col].astype(int)

    split_paths = {
        'train': output / 'public' / 'train.csv',
        'eval': output / 'public' / 'eval.csv',
        'holdout': output / 'private' / 'holdout.csv',
    }
    split_mask = agg['split']
    for split_name in ['train', 'eval', 'holdout']:
        sub = out[split_mask == split_name].sort_values([TIME_COL, ID_COL])
        sub.to_csv(split_paths[split_name], index=False, na_rep='')
        add_check(
            'CSV columns ' + split_name,
            str(list(sub.columns)),
            str(OUT_COLUMNS),
            list(sub.columns) == OUT_COLUMNS,
        )

    return checks
