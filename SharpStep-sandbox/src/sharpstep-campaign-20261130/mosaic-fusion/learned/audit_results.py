"""Cross-check all assigned records and the frozen sentinel against the independent evaluator."""
import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
COMMON = HERE.parent / 'confirm'


def read(path):
    return json.loads(path.read_text())


def main():
    assignment = read(COMMON / 'design.json')['clips']
    gate = read(COMMON / 'open-test.json')
    frozen_sha = hashlib.sha256((HERE / 'FROZEN.json').read_bytes()).hexdigest()
    assert frozen_sha == gate['neural_frozen_sha256']
    checked = {}
    for rel, expected in read(HERE / 'FROZEN.json')['models'].items():
        actual = hashlib.sha256((HERE.parent.parent / rel).read_bytes()).hexdigest()
        assert actual == expected, rel
        checked[rel] = actual
    checked['supplementary_refit'] = hashlib.sha256((HERE/'models/base_refit.pt').read_bytes()).hexdigest()
    assert checked['supplementary_refit'] == read(HERE/'additional-frozen.json')['model_sha256']
    count = 0
    anchors = 0
    base_max_db = 0.
    base_max_mse = 0.
    base_max_track = 0.
    for design in assignment:
        key = design['clip_id']
        for start in (38, 98):
            short = Path(key) / f'{start}.json'
            learned = read(HERE / 'confirm-scores' / short)
            root = read(COMMON / 'scores' / short)
            extra = read(HERE / 'additional/new-after-capture' / short)
            assert root['anchors'] == learned['n']
            anchors += learned['n']
            for light in ('1000', '200', '50'):
                scored = learned['results'][light]
                assert set(scored) == {'raw', 'rgb', 'raw_on_rgb', 'base'}
                for result in scored.values():
                    assert len(result['frame_psnr']) == 12
                    assert result['N'] == 12 * 216 * 384 * 3
                    assert abs(result['sse'] - result['site_sse'] - result['missing_sse']) < 1
                    for tracker in result['tracks'].values():
                        assert tracker['all']['n'] == learned['n']
                assert set(extra['results'][light]) == {'detail_planes', 'base_refit'}
                first = scored['base']
                second = root['results'][light]['base']
                base_max_db = max(base_max_db, abs(first['rgb']['db'][0] - second['rgb']['db'][0]))
                base_max_mse = max(base_max_mse, abs(first['rgb']['mse'][0] - second['rgb']['mse'][0]))
                for method, t in first['tracks'].items():
                    base_max_track = max(base_max_track, abs(t['all']['epe'] - second['tracks'][method]['all']['epe']))
            count += 1
    assert len(assignment) == 45 and count == 90
    assert base_max_db < .001 and base_max_mse < .01 and base_max_track < .005
    result = {
        'worlds': len(assignment), 'windows': count, 'regimes': 3, 'outputs_per_method': count*3*12,
        'color_codes_per_method': count*3*12*216*384*3, 'reference_tracks_per_regime': anchors,
        'baseline_max_diff_vs_parent': {'mean_frame_psnr_db': base_max_db, 'pooled_mse_codes2': base_max_mse, 'epe_px192': base_max_track},
        'frozen_sha256': frozen_sha, 'checked_artifact_sha256': checked, 'no_supplementary_precompletion_files_used': True,
        'supplementary_simple_incremental_vs_archived': read(HERE/'simple-check.json'),
    }
    (HERE/'verification.json').write_text(json.dumps(result, indent=2)+'\n')


if __name__ == '__main__':
    main()
