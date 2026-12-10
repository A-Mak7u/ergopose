"""Build a local, checksummed inventory of ErgoPose package and benchmark membership."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

if __package__:
    from .package_duplicate_audit import kinect_duplicates
else:
    from package_duplicate_audit import kinect_duplicates


RGB_SCHEMA = pa.schema([
    ('package_id', pa.string()), ('source_family', pa.string()), ('included_in_rgb_total', pa.bool_()),
    ('recording_id', pa.string()), ('frame_id', pa.string()), ('split', pa.string()),
    ('recording_group', pa.string()), ('timeline_index', pa.int64()), ('index_basis', pa.string()),
    ('storage_path', pa.string()), ('embedded', pa.bool_()), ('rgb_sha256', pa.binary(32)),
])
RGB_INFO = {
    'lara_v3': ('lara', 'lara-v3-rgb-full', 8189341, 'cc-by-nc-4.0'),
    'safelift': ('safelift', 'safelift-rgb', 18243098, 'cc-by-nc-sa-4.0'),
    'dara': ('dara', 'dara-revised-tests/fixed_rgb', 15118022, 'cc-by-nc-4.0'),
    'dara_full_s1s6': ('dara', 'dara-full-s1s6', 10468175, 'cc-by-nc-4.0'),
    'comfi_v4': ('comfi', 'comfi-v4-rgb', 17223909, 'cc-by-4.0'),
}
EVIDENCE = {
    'lara_v3': {
        'partition_basis': 'Published recording-run and participant IDs; all frames from a participant assigned together.',
        'benchmark_scope': 'Participant-disjoint package; computed pose/phase/risk. Independent source activity only in its separately verified development alignments.',
        'unknowns': ['Independent frame-level action unavailable outside verified RGB/MoCap joins.', 'Expert REBA target absent.'],
    },
    'safelift': {
        'partition_basis': 'Environment plus participant pseudonym inferred from publisher filenames and grouped across views.',
        'benchmark_scope': 'New participant-disjoint split for freshly trained models. Source endpoint measurements/times are independent; phase and risk columns are computed.',
        'unknowns': ['No audited cross-view physical-trial key.', 'Endpoint timing is at whole-second granularity.', 'Expert REBA target absent.'],
    },
    'dara': {
        'partition_basis': 'Six fixed views of the same synchronized publisher recording session and source participant set.',
        'benchmark_scope': 'External session, not six independent groups. Participant-time reference labels only where consensus is established.',
        'unknowns': ['Pose-to-participant identity unresolved.', 'CC01 attributes do not define lift/lower boundaries, joint geometry or expert REBA.', 'Physical trial IDs unavailable.'],
    },
    'dara_full_s1s6': {
        'partition_basis': 'One fixed view each from two independent published session groups, with distinct publisher participants.',
        'benchmark_scope': 'External sessions; optional author-aligned subject-time rows. Excerpts and review clips are subsets.',
        'unknowns': ['Pose-to-participant identity unresolved.', 'No expert REBA or verified lift/lower phase boundaries.', 'Physical trial IDs unavailable.', 'Published face pixelation has spot-check exceptions; local only.'],
    },
    'comfi_v4': {
        'partition_basis': 'Published participant and task recording, all synchronized camera views assigned together.',
        'benchmark_scope': 'Participant-disjoint package; native optical index alignment for the documented channels. Independent geometry has its own calibration and validity filter. Phase/risk are computed.',
        'unknowns': ['Geometry comparisons require known calibration, valid optical/pose captures and a frozen target.', 'Expert REBA target absent.'],
    },
}


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def digest(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def publisher(record, license_id):
    terms = license_id.removeprefix('cc-').removesuffix('-4.0')
    return {'doi': f'10.5281/zenodo.{record}', 'record_url': f'https://zenodo.org/records/{record}',
            'license_spdx': license_id.upper(), 'license_url': f'https://creativecommons.org/licenses/{terms}/4.0/',
            'license_evidence': f'https://zenodo.org/records/{record}#rights'}


def iter_parquet(path, columns):
    for batch in pq.ParquetFile(path).iter_batches(batch_size=1024, columns=columns):
        yield batch.to_pylist()


def jpeg_hash(path):
    with path.open('rb') as stream:
        if stream.peek(2)[:2] != b'\xff\xd8':
            raise ValueError(f'Expected JPEG at {path}')
        return hashlib.file_digest(stream, 'sha256').digest()


def filesystem_rows(file, package, fields, pool):
    seen_paths = set()
    for rows in iter_parquet(file, list(dict.fromkeys([*fields, 'image_path']))):
        paths = [(package / row['image_path']).resolve() for row in rows]
        if any(not path.is_relative_to(package) for path in paths):
            raise ValueError(f'Image path escapes package {package}')
        for row, image_path, sha in zip(rows, paths, pool.map(jpeg_hash, paths), strict=True):
            if image_path in seen_paths:
                raise ValueError(f'Repeated image path {image_path}')
            if row.get('jpeg_sha256') is not None and row['jpeg_sha256'] != sha.hex():
                raise ValueError(f'Package JPEG SHA-256 differs from disk: {image_path}')
            seen_paths.add(image_path)
            yield row, image_path, sha
    images = {p.resolve() for p in (package / 'images').rglob('*.jpg')}
    if images != seen_paths:
        raise ValueError(f'{package}: {len(images - seen_paths)} unindexed or {len(seen_paths - images)} wrongly located JPEGs')


def split_sidecars(package, selected):
    for split in ('train', 'validation', 'test'):
        file = package / f'{split}.parquet'
        ids = [row['frame_id'] for batch in iter_parquet(file, ['frame_id']) for row in batch]
        if len(ids) != len(set(ids)) or set(ids) != selected[split]:
            raise ValueError(f'The aggregate and partition membership differ in {file}')


def lara_recordings(package):
    sources = read_json(package / 'sources.json')
    return {r['video_id']: r for r in sources['videos']}, sources


def dara_recording(video):
    session, subject_ids, camera = video.split('__')
    session_no = int(session.removeprefix('Session_'))
    return f'dara_session_{session_no:02d}', subject_ids.split('-'), int(camera.removeprefix('Fixed_Camera_'))


def package_rows(package_id, base, project, pool):
    family, relative, *_ = RGB_INFO[package_id]
    package = base / relative
    common = ['frame_id', 'split', 'video_id', 'group_id']
    if package_id == 'safelift':
        for file in sorted((package / 'data').glob('*.parquet')):
            split = file.name.split('-', 1)[0]
            for rows in iter_parquet(file, ['image', 'frame_id', 'frame_idx', 'source_video_id',
                                            'participant_id', 'gt_active_phase']):
                for row in rows:
                    raw = row['image']['bytes']
                    if raw is None or raw[:2] != b'\xff\xd8':
                        raise ValueError(f'Expected embedded JPEG in {file}: {row["frame_id"]}')
                    recording, actor = row['source_video_id'], row['participant_id']
                    yield {'frame_id': row['frame_id'], 'recording_id': recording, 'split': split,
                           'recording_group': actor, 'participants': [actor], 'timeline_index': row['frame_idx'],
                           'index_basis': 'sampled_10hz', 'physical_trial': None, 'session': None,
                           'storage_path': file.relative_to(project).as_posix(), 'embedded': True,
                           'source_member': None, 'rgb_sha256': hashlib.sha256(raw).digest(),
                           'author_interval_known': row['gt_active_phase'] is not None}
        return
    if family == 'dara':
        parts = [package] if package_id == 'dara' else [package / name for name in ('session_01', 'session_06')]
        for part in parts:
            fields = [*common, 'native_frame_idx', 'sample_bin_10hz', 'jpeg_sha256', 'persons_detected']
            for row, path, sha in filesystem_rows(part / 'metadata.parquet', part, fields, pool):
                video = row['video_id']
                session, participants, camera = dara_recording(video)
                if session != row['group_id'] or row['split'] != 'external_test':
                    raise ValueError(f'Unexpected DaRA session/partition: {video}')
                yield {'frame_id': row['frame_id'], 'recording_id': video, 'split': row['split'],
                       'recording_group': session, 'participants': participants, 'timeline_index': row['native_frame_idx'],
                       'index_basis': 'native_frame', 'physical_trial': None, 'session': session,
                       'storage_path': path.relative_to(project).as_posix(), 'embedded': False,
                       'source_member': None, 'camera': camera, 'rgb_sha256': sha,
                       'sample_bin_10hz': row['sample_bin_10hz'], 'pose_candidates': row['persons_detected']}
        return
    if package_id == 'lara_v3':
        by_video, _ = lara_recordings(package)
        fields = [*common, 'frame_idx', 'source_archive_member']
    else:
        fields = [*common, 'frame_idx', 'native_frame_idx']
    selected = defaultdict(set)
    for row, path, sha in filesystem_rows(package / 'metadata.parquet', package, fields, pool):
        video, group = row['video_id'], row['group_id']
        selected[row['split']].add(row['frame_id'])
        if package_id == 'lara_v3':
            reference = by_video[video]
            member = row['source_archive_member']
            if (member, group, row['split']) != (reference['source_archive_member'], reference['participant_group'], reference['split']):
                raise ValueError(f'LARa membership differs from source index: {video}')
            trial, camera, index, basis = video, None, row['frame_idx'], 'sampled_10hz'
        else:
            trial, camera = video.rsplit('_camera_', 1)
            camera = int(camera)
            if row['native_frame_idx'] != 4 * row['frame_idx'] or not trial.startswith(group + '_'):
                raise ValueError(f'Unexpected COMFI native index or participant: {row["frame_id"]}')
            member, index, basis = None, row['native_frame_idx'], 'native_frame'
        yield {'frame_id': row['frame_id'], 'recording_id': video, 'split': row['split'],
               'recording_group': group, 'participants': [group], 'timeline_index': index,
               'index_basis': basis, 'physical_trial': trial, 'session': None,
               'storage_path': path.relative_to(project).as_posix(), 'embedded': False,
               'source_member': member, 'camera': camera, 'rgb_sha256': sha}
    split_sidecars(package, selected)


def legacy_rows(legacy, project, pool, safelift_video):
    fields = ['frame_id', 'frame_idx', 'video_id', 'split', 'domain']
    for row, path, sha in filesystem_rows(legacy / 'metadata.parquet', legacy, fields, pool):
        old_id = row['video_id']
        if row['domain'].startswith('safelift_'):
            group = safelift_video[old_id]['recording_group']
            package_id, family = 'legacy_v1_safelift', 'safelift'
        elif row['domain'] == 'youtube_mmh':
            group = None
            package_id, family = 'legacy_v1_youtube', 'youtube'
        else:
            raise ValueError(f'Unrecognized v1 domain: {row["domain"]}')
        yield {'frame_id': row['frame_id'], 'recording_id': old_id, 'split': row['split'],
               'recording_group': group, 'timeline_index': row['frame_idx'],
               'index_basis': 'sampled_10hz', 'storage_path': path.relative_to(project).as_posix(),
               'embedded': False, 'rgb_sha256': sha, 'package_id': package_id, 'source_family': family,
               'included_in_rgb_total': False}


def write_rows(writer, records):
    if records:
        writer.write_table(pa.Table.from_pylist(records, schema=RGB_SCHEMA))
        records.clear()


def update_recordings(by_video, row):
    index = row['timeline_index']
    fields = {k: row.get(k) for k in ('split', 'recording_group', 'participants', 'physical_trial',
                                      'session', 'source_member', 'camera', 'index_basis')}
    current = by_video.setdefault(row['recording_id'], {**fields, 'rgb_rows': 0, 'min_index': index, 'max_index': index})
    if any(current[k] != v for k, v in fields.items()):
        raise ValueError(f'Recording group, split or source fields changed: {row["recording_id"]}')
    current['rgb_rows'] += 1
    current['min_index'] = min(index, current['min_index'])
    current['max_index'] = max(index, current['max_index'])


def partitions(by_video):
    sets = defaultdict(lambda: {'participant_ids': set(), 'recording_ids': set(), 'physical_trial_ids': set(), 'session_ids': set()})
    rows = Counter()
    for video, record in by_video.items():
        split = record['split']
        sets[split]['recording_ids'].add(video)
        sets[split]['participant_ids'].update(record['participants'] or [])
        for field, name in [('physical_trial', 'physical_trial_ids'), ('session', 'session_ids')]:
            if record[field] is not None:
                sets[split][name].add(record[field])
        rows[split] += record['rgb_rows']
    return {split: {'rgb_rows': rows[split], **{k: sorted(v) for k, v in fields.items()}} for split, fields in sorted(sets.items())}


def conflicts(parts, names):
    return {f'{left}/{right}': {name: sorted(parts[left][name] & parts[right][name]) for name in names
                                if parts[left][name] & parts[right][name]}
            for left, right in combinations(sorted(parts), 2)}


def aggregate_release(base, project, legacy, output, workers):
    inventories = {}
    content = defaultdict(Counter)
    partition_hashes = defaultdict(lambda: defaultdict(set))
    keys_by_source = set()
    legacy_historical = defaultdict(Counter)
    old_safelift_videos = defaultdict(set)
    old_safelift_groups = defaultdict(set)
    current_safelift_keys = {}
    cross_safelift = defaultdict(lambda: {'shared_source_keys': 0, 'shared_exact_jpeg_bytes': 0,
                                          'recording_ids': set(), 'participant_ids': set()})
    with ThreadPoolExecutor(max_workers=workers) as pool, pq.ParquetWriter(output, RGB_SCHEMA, compression='zstd') as writer:
        staged = []
        for package_id, (family, relative, record, license_id) in RGB_INFO.items():
            frame_ids = set()
            by_video = {}
            counts = Counter()
            bins = defaultdict(set)
            for row in package_rows(package_id, base, project, pool):
                key = family, row['recording_id'], row['index_basis'], row['timeline_index']
                if key in keys_by_source or row['frame_id'] in frame_ids:
                    raise ValueError(f'Nonunique source sample or frame identifier: {key}, {row["frame_id"]}')
                keys_by_source.add(key)
                frame_ids.add(row['frame_id'])
                content[package_id][row['rgb_sha256']] += 1
                partition_hashes[package_id][row['split']].add(row['rgb_sha256'])
                update_recordings(by_video, row)
                counts['rgb_rows'] += 1
                if 'pose_candidates' in row:
                    counts['rgb_rows_with_at_least_one_pose'] += row['pose_candidates'] > 0
                    bins[row['recording_id']].add((row['sample_bin_10hz'], row['timeline_index']))
                if 'author_interval_known' in row:
                    counts['rows_with_known_author_active_interval_status'] += row['author_interval_known']
                if package_id == 'safelift':
                    current_safelift_keys[(row['recording_id'], row['timeline_index'])] = row['rgb_sha256']
                staged.append({**row, 'package_id': package_id, 'source_family': family, 'included_in_rgb_total': True})
                if len(staged) >= 4096:
                    write_rows(writer, staged)
            if counts['rgb_rows'] == 0:
                raise ValueError(f'Empty required RGB package: {relative}')
            by_split = partitions(by_video)
            identity_conflicts = conflicts({k: {f: set(v) for f, v in p.items() if f.endswith('_ids')}
                                            for k, p in by_split.items()},
                                           ('participant_ids', 'recording_ids', 'physical_trial_ids', 'session_ids'))
            if any(identity_conflicts.values()):
                raise ValueError(f'Overlapping {package_id} split membership: {identity_conflicts}')
            splits = sorted(by_split)
            cross = {f'{left}/{right}': len(partition_hashes[package_id][left] & partition_hashes[package_id][right])
                     for left, right in combinations(splits, 2)}
            inventories[package_id] = {
                **publisher(record, license_id), 'path': relative, 'source_family': family, **EVIDENCE[package_id],
                'counts': dict(counts), 'recordings': by_video, 'splits': by_split,
                'repeated_jpeg_rows_within_package': counts['rgb_rows'] - len(content[package_id]),
                'cross_split_exact_jpeg_hashes': cross, 'cross_split_membership': identity_conflicts,
            }
            if family == 'dara':
                inventories[package_id]['author_time_reference'] = check_dara(base / relative, package_id, bins)
            print(f'{package_id}: {counts["rgb_rows"]:,} frames; {len(by_video)} recordings', flush=True)
        digest_overlaps = {f'{a}/{b}': len(content[a].keys() & content[b].keys())
                           for a, b in combinations(RGB_INFO, 2)}
        release_hashes = set().union(*(content[p].keys() for p in RGB_INFO))
        if legacy is not None:
            safelift_video = inventories['safelift']['recordings']
            unique_legacy_keys = set()
            for row in legacy_rows(legacy, project, pool, safelift_video):
                package_id, split = row['package_id'], row['split']
                video, index, sha = row['recording_id'], row['timeline_index'], row['rgb_sha256']
                key = package_id, video, index
                if key in unique_legacy_keys:
                    raise ValueError(f'Repeated v1 sampled frame key: {key}')
                unique_legacy_keys.add(key)
                legacy_historical[package_id][split] += 1
                content[package_id][sha] += 1
                partition_hashes[package_id][split].add(sha)
                if package_id == 'legacy_v1_safelift':
                    participant = safelift_video[video]['recording_group']
                    old_safelift_videos[split].add(video)
                    old_safelift_groups[split].add(participant)
                    new_split = safelift_video[video]['split']
                    pair = cross_safelift[(split, new_split)]
                    pair['recording_ids'].add(video)
                    pair['participant_ids'].add(participant)
                    exact = current_safelift_keys.get((video, index))
                    pair['shared_source_keys'] += exact is not None
                    pair['shared_exact_jpeg_bytes'] += exact == sha
                staged.append(row)
                if len(staged) >= 4096:
                    write_rows(writer, staged)
        write_rows(writer, staged)
    legacy_report = None
    if legacy is not None:
        legacy_report = {
            'reason_excluded_from_release_rgb_total': 'Historical SAFELIFT reuses publisher observations. YouTube rights were not established.',
            'rows_by_source_and_split': legacy_historical,
            'unique_jpeg_hashes': {pkg: len(content[pkg]) for pkg in legacy_historical},
            'exact_hash_overlap_with_release': {pkg: len(content[pkg].keys() & release_hashes) for pkg in legacy_historical},
            'safelift_recording_ids_by_legacy_split': {k: sorted(v) for k, v in old_safelift_videos.items()},
            'safelift_participant_ids_by_legacy_split': {k: sorted(v) for k, v in old_safelift_groups.items()},
            'safelift_legacy_test_participant_ids_in_legacy_train': sorted(old_safelift_groups['test'] & old_safelift_groups['train']),
            'safelift_overlap_by_legacy_split_and_current_split': {
                f'{old}/{new}': {**row, 'recording_ids': sorted(row['recording_ids']),
                                 'participant_ids': sorted(row['participant_ids'])}
                for (old, new), row in sorted(cross_safelift.items())},
            'youtube_license_status': 'No source-specific rights established for the retained videos.',
        }
    return inventories, digest_overlaps, len(release_hashes), legacy_report


def check_dara(package, package_id, bins):
    if package_id == 'dara':
        sets = list(bins.values())
        if not sets or any(ticks != sets[0] for ticks in sets):
            raise ValueError('The six synchronized DaRA sample indices differ')
        [session] = {dara_recording(video)[0] for video in bins}
        native_to_bin = {native: tick for tick, native in sets[0]}
        table = package / 'cc01_reference_at_sampled_frames.parquet'
        sources = [(table, session, native_to_bin, 'consensus_cc01')]
    else:
        sources = []
        for video, pairs in bins.items():
            session, _, _ = dara_recording(video)
            part = f'session_{session.rsplit("_", 1)[1]}'
            sources.append((package / part / 'revised_subject_time_reference.parquet', session,
                            {native: tick for tick, native in pairs}, 'eligible_cc01'))
    output = {}
    for path, session, index, eligibility in sources:
        eligible = 0
        keys = set()
        participants = {p for video in bins if dara_recording(video)[0] == session for p in dara_recording(video)[1]}
        columns = ['native_frame_idx', 'subject_id', eligibility]
        if package_id != 'dara':
            columns += ['sample_bin_10hz', 'video_id']
        for rows in iter_parquet(path, columns):
            for row in rows:
                native, person = row['native_frame_idx'], row['subject_id']
                key = native, person
                if native not in index or person not in participants or key in keys:
                    raise ValueError(f'Incorrect DaRA native key: {path}, {key}')
                if package_id != 'dara' and (index[native] != row['sample_bin_10hz'] or row['video_id'] not in bins):
                    raise ValueError(f'Incorrect DaRA sampled tick or video: {path}, {key}')
                keys.add(key)
                eligible += bool(row[eligibility])
        output[session] = {'sha256': digest(path), 'author_subject_time_rows': len(keys),
                           'rows_eligible_under_source_package_rule': eligible,
                           'author_subject_ids': sorted(participants),
                           'linked_rgb_native_ticks_per_view': len(index), 'pose_to_subject_join': False}
    return output


def check_comfi(base, inventory):
    file = base / RGB_INFO['comfi_v4'][1] / 'optical_alignment.csv'
    with file.open(newline='') as stream:
        records = list(csv.DictReader(stream))
    mapped = {}
    for row in records:
        video = f'comfi_{row["participant"]}_{row["task"].lower()}_camera_{row["camera"]}'
        if video in mapped:
            raise ValueError(f'Duplicate optical map {video}')
        mapped[video] = row
    if set(mapped) != set(inventory['recordings']):
        raise ValueError('COMFI optical and RGB recording inventories differ')
    eligible_recordings = 0
    eligible_rgb = 0
    for video, meta in inventory['recordings'].items():
        row = mapped[video]
        eligible = row['index_join_available'].lower() == 'true' and meta['max_index'] < min(
            int(row['native_timestamp_rows']), int(row['optical_center_rows']))
        meta['index_aligned_optical_geometry_available'] = eligible
        eligible_recordings += eligible
        eligible_rgb += meta['rgb_rows'] * eligible
    return {'receipt_sha256': digest(file), 'recordings_with_native_index_coverage': eligible_recordings,
            'rgb_rows_with_recording_native_index_coverage': eligible_rgb,
            'does_not_itself_establish_camera_calibration_or_valid_pose': True}


def sensor_inventory(base):
    package = base / 'virginia-tech-kinect'
    by_split = {}
    groups = {}
    for file in sorted(package.glob('*.parquet')):
        trials = Counter()
        for rows in iter_parquet(file, ['participant_id', 'source_trial']):
            trials.update((row['participant_id'], row['source_trial']) for row in rows)
        groups[file.stem] = {'participant_ids': {participant for participant, _ in trials},
                            'trial_ids': {f'{participant}/{trial}' for participant, trial in trials}}
        by_split[file.stem] = {'kinematic_sample_rows': sum(trials.values()), 'table_sha256': digest(file),
                              'trial_membership': [{'participant_id': participant, 'source_trial': trial, 'rows': count}
                                                   for (participant, trial), count in sorted(trials.items())]}
    report = kinect_duplicates(base)
    intersections = conflicts(groups, ('participant_ids', 'trial_ids'))
    if (sum(s['kinematic_sample_rows'] for s in by_split.values()) != report['kinematic_rows'] or
            len(set().union(*(group['trial_ids'] for group in groups.values()))) != report['trial_trajectories'] or
            any(intersections.values())):
        raise ValueError('Partition membership and exact Virginia Tech sample/trial audit disagree')
    return {**publisher(23669308, 'cc-by-4.0'), 'unit': '10 Hz Kinect sample', 'rgb_rows': 0,
            'participants': len(set().union(*(group['participant_ids'] for group in groups.values()))),
            'samples': report['kinematic_rows'], 'physical_trials': report['trial_trajectories'],
            'splits': by_split, 'cross_split_membership': intersections, 'exact_repeat_audit': report,
            'benchmark_scope': 'Separate publisher participant/trial groups; only local Kinect kinematics and source trial/action context.',
            'unknowns': ['No RGB in this package.', 'No independent RGB pose, carry-event or expert REBA reference.']}


def evidence_rows(paths, project):
    return [{'path': path.resolve().relative_to(project).as_posix(), 'sha256': digest(path)}
            for path in paths]


def write_release(output, result):
    target = output / 'manifest.json'
    pending = output / '.manifest.json.partial'
    pending.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + '\n', encoding='utf-8')
    pending.replace(target)
    checksums = output / '.checksums.sha256.partial'
    index = result['rgb_sample_index']
    checksums.write_text(f'{digest(target)}  {target.name}\n{index["sha256"]}  {index["path"]}\n')
    checksums.replace(output / 'checksums.sha256')


def attach_evidence(args):
    output = args.out.resolve()
    target = output / 'manifest.json'
    previously_verified = dict(line.strip().split('  ', 1)[::-1]
                               for line in (output / 'checksums.sha256').read_text().splitlines())
    result = read_json(target)
    index = result['rgb_sample_index']
    if (digest(target) != previously_verified.get(target.name) or
            digest(output / index['path']) != index['sha256'] or previously_verified.get(index['path']) != index['sha256']):
        raise ValueError('Verify the previous release manifest and sample index before attaching evidence')
    key = 'other_local_benchmark_evidence_not_in_release_totals'
    verified = {row['path']: row for row in result[key]}
    verified.update((row['path'], row) for row in evidence_rows(args.additional_evidence, args.project.resolve()))
    result[key] = [verified[path] for path in sorted(verified)]
    write_release(output, result)
    print(f'{len(verified)} linked supplemental local evidence files', flush=True)


def run(args):
    base = args.base.resolve()
    project = args.project.resolve()
    output = args.out.resolve()
    output.mkdir(parents=True, exist_ok=True)
    legacy = args.legacy.resolve() if args.legacy else None
    inventory = read_json(args.source_inventory)
    index = output / 'rgb_samples.parquet'
    staged_index = output / '.rgb_samples.parquet.partial'
    packages, overlap, distinct, historical = aggregate_release(base, project, legacy, staged_index, args.workers)
    measured = {key: value['counts']['rgb_rows'] for key, value in packages.items()}
    expected = {row['id']: row['rgb_frames'] for row in inventory['sources'] if 'rgb_frames' in row}
    if measured != expected or sum(measured.values()) != inventory['rgb_package_frames']:
        raise ValueError(f'Physical package counts differ from the existing inventory: {measured} vs {expected}')
    comfi = check_comfi(base, packages['comfi_v4'])
    sensors = sensor_inventory(base)
    cohorts = {session: data['author_subject_ids'] for package in ('dara', 'dara_full_s1s6')
               for session, data in packages[package]['author_time_reference'].items()}
    lara = base / RGB_INFO['lara_v3'][1]
    _, author_lara = lara_recordings(lara)
    label_lara = read_json(base / 'lara-v3-author-activity-dev/verification.json')
    references = [lara / 'sources.json', lara / 'verification.json', lara / 'visual_qc.json',
                  base / 'lara-v3-author-activity-dev/verification.json', base / 'safelift-rgb/stats.json',
                  base / 'dara-revised-tests/fixed_rgb/verification.json',
                  base / 'dara-full-s1s6/session_01/verification.json', base / 'dara-full-s1s6/session_06/verification.json',
                  base / 'dara-full-s1s6/output_privacy_review.json', base / 'comfi-v4-rgb/optical_alignment.csv',
                  base / 'virginia-tech-kinect/stats.json']
    receipts = {path.relative_to(project).as_posix(): digest(path) for path in references}
    packages['lara_v3']['source_archive_publisher_md5'] = author_lara['source_archive_md5']
    packages['lara_v3']['independent_development_activity_join'] = {
        'rows': label_lara['joined_rows'], 'eligible_videos': label_lara['videos'], 'scope': label_lara['split_scope']}
    packages['comfi_v4']['optical_index_eligibility'] = comfi
    external = evidence_rows(args.additional_evidence, project)
    staged_index.replace(index)
    result = {
        'schema_version': 1, 'use_status': 'local research registry; no public release decision',
        'input_source_inventory': {'path': args.source_inventory.resolve().relative_to(project).as_posix(),
                                   'sha256': digest(args.source_inventory)},
        'source_receipts_sha256': receipts, 'rgb_sample_index': {'path': index.name, 'sha256': digest(index),
            'rows_including_legacy': pq.ParquetFile(index).metadata.num_rows, 'path_basis': 'project root'},
        'retained_rgb_rows': sum(measured.values()), 'unique_exact_rgb_sha256_digests': distinct,
        'exact_duplicate_release_rgb_rows': sum(measured.values()) - distinct,
        'recordings_with_retained_rgb': sum(len(p['recordings']) for p in packages.values()),
        'unlike_units': 'RGB samples per view, physical trial/session counts, sensor samples and authors’ person-time labels remain distinct.',
        'split_name_scope': 'Each source has its own split protocol; this registry does not prescribe a single pooled benchmark.',
        'rgb_packages': packages, 'exact_sha256_intersections_between_release_packages': overlap,
        'dara_author_participant_ids_by_session': cohorts,
        'dara_cross_session_participant_id_intersections': {
            f'{left}/{right}': sorted(set(cohorts[left]) & set(cohorts[right]))
            for left, right in combinations(sorted(cohorts), 2)},
        'sensor_packages': {'virginia_tech_mmh': sensors}, 'historical_v1': historical,
        'other_local_benchmark_evidence_not_in_release_totals': external,
        'benchmark_eligibility_warnings': [
            'Do not use a historical v1-trained or v1-tuned checkpoint as independent on current SAFELIFT held-out participant groups. Use the source-key and participant overlap matrix.',
            'For DaRA and COMFI, all synchronized camera views/derived clips from the same physical capture must remain in the same benchmark partition.',
            'Source-label eligibility, action semantics, image privacy and rights are source-specific. Pseudo-labels and missing author labels are not external reference positives or negatives.',
            'Exact byte equality cannot detect recompression, different views, near-duplicate frames or repeated trials without a source key. Across distinct datasets global participant identity is unknown.',
        ],
    }
    write_release(output, result)
    print(json.dumps({key: result[key] for key in ('retained_rgb_rows', 'unique_exact_rgb_sha256_digests',
          'recordings_with_retained_rgb', 'exact_duplicate_release_rgb_rows')}, indent=2), flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    parser.add_argument('--base', type=Path)
    parser.add_argument('--source-inventory', type=Path)
    parser.add_argument('--legacy', type=Path)
    parser.add_argument('--additional-evidence', type=Path, action='append', default=[])
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--attach-evidence-only', action='store_true', help='Checksum and attach inputs without reindexing RGB')
    args = parser.parse_args()
    if args.attach_evidence_only:
        if not args.additional_evidence:
            parser.error('--attach-evidence-only requires at least one --additional-evidence')
        attach_evidence(args)
    else:
        if args.base is None or args.source_inventory is None or args.workers < 1:
            parser.error('Building requires --base, --source-inventory and at least one worker')
        run(args)


if __name__ == '__main__':
    main()
