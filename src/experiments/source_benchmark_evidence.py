"""Record local benchmark and source-pilot evidence outside the packaged RGB total."""
import argparse
from collections import Counter, defaultdict
from hashlib import file_digest, sha256
import json
from pathlib import Path
import subprocess

import numpy as np


def read(path):
    return json.loads(path.read_text())


def checksum_record(path, root):
    with path.open('rb') as handle:
        checksum = file_digest(handle, 'sha256').hexdigest()
    return {'path': str(path.relative_to(root)), 'sha256': checksum}


def recs(clips):
    return [{key: clip[key] for key in ('video_id', 'take_id', 'frames', 'known_intervals', 'carry_events') if key in clip}
            for clip in clips]


def ticks(clips):
    return {'recordings': len(clips), 'nominal_rgb_ticks_10hz': sum(row['frames'] for row in clips),
            'known_ticks': sum(b - a + 1 for row in clips for a, b in row['known_intervals']),
            'positive_carry_intervals_on_camera_grid': sum(len(row['carry_events']) for row in clips)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--project', type=Path, default=Path.cwd())
    args = parser.parse_args()
    root = args.project.resolve()
    data = root / 'data'
    sources = data / 'sources'
    experiments = data / 'ergopose-mmh-v2/experiments'

    def receipt(path):
        return checksum_record(path, root)

    registry = {}
    ut_dir = experiments / 'utkinect_author_carry'
    ut = read(ut_dir / 'source_manifest.json')
    ut_verify = read(ut_dir / 'package_verification.json')
    registry['utkinect_action3d'] = {
        'role': 'external carry evaluation only', 'license_status': 'Official project requests citation; explicit redistribution terms unavailable.',
        'license_evidence': ut['source'], 'participants': sorted({r['participant_id'] for r in ut['recordings']}),
        'recordings': [{k: r[k] for k in ('video_id', 'participant_id', 'original_jpeg_frames', 'sampled_frames')}
                       for r in ut['recordings']],
        'counts': {k: ut_verify[k] for k in ('nominal_10hz_samples', 'retained_pose_frames', 'decoded_source_jpegs')},
        'known_reference_counts_before_common_prediction_support': ut['reference_counts'],
        'unknowns': [ut['timing'], ut['negative_rule']],
        'receipts': [receipt(ut_dir / name) for name in ('source_manifest.json', 'package_verification.json')],
    }

    uw_path = experiments / 'carry-motion/uw-all19-reference.json'
    uw_audit = experiments / 'carry-motion/uw-iom/visual_alignment_audit.json'
    uw = read(uw_path)['clips']
    registry['uw_iom_v3'] = {
        'role': 'external carry evaluation only', 'license_spdx': 'CC-BY-4.0',
        'license_evidence': 'https://data.mendeley.com/datasets/xwzzkxtf9s/3',
        'counts': ticks(uw), 'recordings': recs(uw),
        'partition_basis': 'Publisher describes one participant per source recording. Release clip ID is the source recording/physical-session group.',
        'excluded_recording': '15, published trim count inconsistent with supplied label rows; excluded before scoring.',
        'unknowns': ['Unknown outside label support, even when object carry remains visible.',
                     'Publisher index-origin convention unresolved; a separate alternate-origin manifest provides sensitivity.'],
        'receipts': [receipt(path) for path in (uw_path, uw_audit, experiments / 'uw_iom_v3_source_audit.json',
                     experiments / 'carry-motion/uw-iom/author_reference_10hz_index_origin_sensitivity_all19.json')],
    }

    mind_base = sources / 'mindseye2015-carry-pilot'
    mind = read(mind_base / 'carry_reference_10hz.json')
    mind_finetune_path = experiments / 'carry-detector-finetune/mind/manifest.json'
    mind_finetune = read(mind_finetune_path)['rows']
    mind_partitions = defaultdict(Counter)
    for row in mind_finetune:
        mind_partitions[row['split']][row['group'].removeprefix('mind:')] += 1
    mind_evaluation_groups = {row['take_id'] for row in mind['clips']}
    registry['mindseye2015'] = {
        'role': 'external RGB/object benchmark and separate detector-training source; not independent across those uses without disjoint take IDs',
        'license_spdx': 'CC-BY-4.0', 'license_evidence': 'https://archive.researchdata.leeds.ac.uk/7/',
        'counts': {**ticks(mind['clips']), 'author_physical_takes': len({row['take_id'] for row in mind['clips']})},
        'recordings': recs(mind['clips']), 'partition_basis': 'All three cameras for a physical take share the author take group.',
        'carry_detector_finetune_rows_by_split_and_physical_take': dict(mind_partitions),
        'finetuned_detector_source_overlaps_with_external_event_reference': {
            split: sorted(mind_evaluation_groups & group.keys()) for split, group in mind_partitions.items()},
        'unknowns': ['All-author actor identity across takes unavailable here.', mind['known_scope'], mind['paper_table2_notes']],
        'receipts': [receipt(mind_finetune_path),
                     *[receipt(mind_base / name) for name in ('source_manifest.json', 'carry_reference_10hz.json', 'checksums.sha256')]],
    }

    sync_path = experiments / 'syncmmh_overnight_manifest.json'
    sync_receipt = experiments / 'syncmmh_metadata_inventory.json'
    sync = read(sync_path)
    sync_parts = defaultdict(lambda: {'subjects': set(), 'recording_ids': set(), 'window_counts': Counter()})
    for row in sync:
        split = sync_parts[row['split']]
        split['subjects'].add(row['subject'])
        split['recording_ids'].add(row['recording'])
        split['window_counts'][row['label']] += 1
    registry['syncmmh'] = {
        'role': 'pose-only transfer fit and within-source split; excluded from RGB release total',
        'license_spdx': 'CC-BY-4.0',
        'license_evidence': 'https://raw.githubusercontent.com/s2h22/SyncMMH/b55bb2e4d8d2a6d6426510bbf5f13b2e1da20317/LICENSE',
        'retained_pose_windows': len(sync),
        'split_membership': {key: {name: sorted(value) if isinstance(value, set) else value for name, value in part.items()}
                             for key, part in sync_parts.items()},
        'unknowns': ['Publisher pose/camera observations only in this package. Per-camera windows do not establish unique physical trials.',
                     'Window carry task label does not establish onset/end of transport.'],
        'receipts': [receipt(sync_path), receipt(sync_receipt)],
    }

    for dataset, root_dir, role in (
        ('meva_cargo_development_four', experiments / 'carry-detector-finetune/holdout', 'retrospective development after prior scores were inspected'),
        ('meva_person_recall_six', experiments / 'carry-recall/holdout', 'frozen evaluation of a cargo/person-recall protocol'),
    ):
        reference_path = root_dir / 'reference.json'
        reference = read(reference_path)
        actor_path = root_dir / 'actor_reference.json'
        authors = read(actor_path)['events']
        registry[dataset] = {
            'role': role, 'license_spdx': 'CC-BY-4.0', 'license_evidence': reference['source_license'],
            'counts': {**ticks(reference['clips']), 'author_actor_events': len(authors)},
            'recordings': [{'recording_date': clip['recording_date'], **rec} for clip, rec in zip(reference['clips'], recs(reference['clips']), strict=True)],
            'author_actor_ids_by_video': {clip['video_id']: sorted({str(row['person_id']) for row in authors
                                           if row['video_id'] == clip['video_id']}) for clip in reference['clips']},
            'partition_basis': reference['preselection'],
            'unknowns': ['Publisher actor IDs are video-specific, no cross-video/participant disjointness claim.',
                         'Evaluation scope is heavy or oversize cargo, covering pick up/put down contact as the author protocol specifies.'],
            'receipts': [receipt(reference_path), receipt(actor_path), receipt(root_dir / 'checksums.sha256')],
        }

    for name, dirname in [('core4d', 'core4d-carry-pilot'), ('hum4d', 'hum4d-occlusion-pilot')]:
        directory = sources / dirname
        item = read(directory / 'source_manifest.json')
        registry[name] = {'role': 'small pilot only', 'license_spdx': 'CC-BY-4.0',
            'license_evidence': item.get('author_docs', item['project']),
            'membership': item.get('sequences', {'physical_take': item.get('take'), 'camera': item.get('calibration_camera')}),
            'unknowns': ['Pilot is not a grouped population benchmark; no cross-take distinct participant assertion.',
                *(['Hugging Face card says MIT; author instructions state CC BY 4.0. Keep both metadata facts; do not substitute one silently.']
                  if name == 'core4d' else [])],
            'receipts': [receipt(directory / path) for path in ('source_manifest.json', 'verification.json', 'checksums.sha256')]}

    lqi = sources / 'lqi2mj'
    registry['lqi2mj'] = {
        'role': 'two-lift local optical projection/occlusion pilot only', 'license_status': 'Dataverse record has bespoke data-use terms, not an open media license.',
        'license_evidence': 'https://entrepot.recherche.data.gouv.fr/api/datasets/:persistentId/?persistentId=doi:10.57745/LQI2MJ',
        'unknowns': ['Publisher terms specify non-transferable use and signed Data Usage Charter for access. Source-code README Etalab 2.0 is separate.'],
        'receipts': [receipt(lqi / path) for path in ('source-readme.md', 'data-charter.pdf', 'markers.zip')],
    }

    for directory in sorted((experiments / 'goal-ergopose/source-pilot').glob('robomocap-*')):
        source = directory / 'source_manifest.json'
        annotation_path = directory / 'annotations.json'
        verification_path = directory / 'pilot_verification.json'
        if not source.is_file() or not (directory / 'videos/third_person.mp4').is_file():
            continue
        if not annotation_path.is_file() and not verification_path.is_file():
            continue
        info = read(source)
        meta = read(directory / 'meta.json')
        author = read(annotation_path) if annotation_path.is_file() else {'episodes': []}
        optical = read(verification_path) if verification_path.is_file() else None
        subprocess.run(['sha256sum', '-c', '--quiet', 'checksums.sha256'], cwd=directory, check=True)
        media = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0',
            '-show_entries', 'stream=width,height,r_frame_rate,nb_read_frames,duration', '-count_frames', '-of', 'json',
            str(directory / 'videos/third_person.mp4')]))['streams'][0]
        with np.load(directory / 'videos/frame_timestamps.npz', allow_pickle=False) as archive:
            frames, camera_t = archive['third_person_frame_index'], archive['third_person_t']
        with np.load(directory / 'motions/markers.npz', allow_pickle=False) as archive:
            markers_t = archive['t']
        if not np.array_equal(frames, np.arange(len(frames))) or len(frames) != int(media['nb_read_frames']) or np.any(np.diff(camera_t) <= 0):
            raise ValueError(f'Incomplete RoboMoCap camera clock: {directory}')
        person = sha256(f'robomocap:{meta["participant"]}'.encode()).hexdigest()[:16]
        candidates = np.searchsorted(markers_t, camera_t)
        right = np.clip(candidates, 0, len(markers_t) - 1)
        left = np.clip(candidates - 1, 0, len(markers_t) - 1)
        delta = np.minimum(np.abs(camera_t - markers_t[left]), np.abs(camera_t - markers_t[right]))
        episodes = [{'native_rgb_ticks_in_composite_interval': int(((camera_t >= episode['t_start']) &
                                                                       (camera_t < episode['t_end'])).sum()),
                     'publisher_episode_id': episode['id'], 'composite_action': episode['action']}
                    for episode in author['episodes'] if episode['quality'] == 'valid']
        [publisher_split] = [path.stem for path in (directory / 'metadata/splits').glob('*.txt')
                             if info['session'] in {line.strip() for line in path.read_text().splitlines()}]
        if optical is not None and (optical['source_manifest_sha256'] != receipt(source)['sha256'] or
                                    optical['nominal_join_pairs_30hz'] != len(camera_t) or
                                    optical['optical_frame_count'] != len(markers_t) or
                                    optical['publisher_release_split'] != publisher_split):
            raise ValueError(f'RoboMoCap optical pilot receipt does not match source clocks: {directory}')
        sanity = meta.get('sanity')
        publisher_quality = sanity.get('verdict') if isinstance(sanity, dict) else sanity
        evidence_files = [source, directory / 'checksums.sha256', directory / 'README.md']
        if annotation_path.is_file():
            evidence_files.append(annotation_path)
        if optical is not None:
            evidence_files += [verification_path, directory / 'exo_optical_join_10hz.csv']
        registry[directory.name] = {
            'role': 'local source-only synchronized optical/RGB pilot; no model tuning or whole-event claim',
            'license_spdx': 'CC-BY-4.0', 'license_evidence': info['source'] + '/blob/' + info['revision'] + '/README.md',
            'project': info['project'], 'publisher_revision': info['revision'], 'publisher_session_path': info['session'],
            'physical_session_id': meta['session_id'], 'participant_group_key': f'robomocap:{person}',
            'participant_key_scope': 'Stable hashed publisher participant field across this source only; raw field omitted.',
            'publisher_split': publisher_split, 'publisher_quality': publisher_quality,
            'source_native_rgb': media, 'publisher_clock_ticks': int(len(camera_t)),
            'clock_timing_max_abs_deviation_from_30hz_seconds': float(np.max(np.abs(camera_t - frames / 30))),
            'optical_rows_marker_time_grid': int(len(markers_t)),
            'camera_frames_with_nearest_optical_sample_within_10ms': int((delta <= .010).sum()),
            'maximum_nearest_optical_time_gap_seconds': float(delta.max()),
            'verified_artifacts': len(info['files']), 'author_valid_composite_task_episodes': episodes,
            'unknowns': ['Matching clock ticks verify timing support only. Marker completeness and third-person projection calibration are unverified.',
                         'Composite pickup-carry-place episode bounds supply no independent internal transport/lift boundary.',
                         'All camera views, labels, sensors and clips from this physical session share one group.'],
            'receipts': [receipt(path) for path in evidence_files],
            'optical_reference': {key: optical[key] for key in (
                'nominal_join_pairs_10hz', 'optical_marker_eligibility_pairs_10hz',
                'optical_marker_eligibility_pairs_30hz', 'clock_check',
                'exocentric_world_to_image_calibration_in_session_camera_poses',
                'derived_transport_rule', 'derived_transport_candidates')
            } if optical is not None else None,
        }

    result = {'schema_version': 1, 'status': 'supplemental local evidence; excluded from all five-package RGB totals',
              'sources': registry}
    out = experiments / 'source-release/benchmark_evidence.json'
    staging = out.with_suffix('.partial.json')
    staging.write_text(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False) + '\n')
    staging.replace(out)
    print(out)
    print(list(registry))

if __name__ == '__main__':
    main()
