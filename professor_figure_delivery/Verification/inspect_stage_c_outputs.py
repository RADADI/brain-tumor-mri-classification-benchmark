from collections import Counter
from csv import DictReader
from hashlib import file_digest, sha1, sha256
from pathlib import Path, PurePosixPath
import json
import math
import statistics
import struct
import subprocess
import sys

def read_csv(path):
    with path.open(newline='') as stream:
        return list(DictReader(stream))

def digest(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()

def require(condition, message):
    if not condition:
        raise SystemExit(message)

output = Path(sys.argv[1])
classes = ('glioma', 'meningioma', 'notumor', 'pituitary')
test = Path('DatasetNew/Testing')
actual_paths = sorted(path.relative_to(test).as_posix() for path in test.rglob('*.jpg'))
git_listing = subprocess.check_output(['git', 'ls-tree', '-rz', 'HEAD', '--', test.as_posix()])
git_blobs = {}
for line in git_listing.split(b'\0'):
    if line:
        fields, path = line.split(b'\t')
        git_blobs[Path(path.decode()).relative_to(test).as_posix()] = fields.split()[2].decode()

require(len(actual_paths) == 1600 and set(git_blobs) == set(actual_paths), 'Image inventory differs from HEAD')
require(Counter(PurePosixPath(p).parts[0] for p in actual_paths) == dict.fromkeys(classes, 400),
        'Test images are not balanced across the four recorded classes')
ordered = sha256()
for relative in actual_paths:
    data = (test / relative).read_bytes()
    actual_git_blob = sha1(f'blob {len(data)}\0'.encode() + data).hexdigest()
    require(actual_git_blob == git_blobs[relative], f'Image bytes differ from HEAD: {relative}')
    ordered.update(json.dumps([relative, sha256(data).hexdigest()]).encode('utf-8') + b'\n')
print(f'All 1600 image paths and bytes match HEAD. Ordered SHA-256: {ordered.hexdigest()}')

expected_activations = {'convnext_tiny': 'features.7', 'swin_tiny': 'features.7'}
for model in (sys.argv[2:] or expected_activations):
    layer = expected_activations[model]
    observed = output / model
    original = Path('publication_outputs_modern') / f'benchmark_{model}' / 'seed_123'
    config = json.loads((original / 'config.json').read_text())
    report = json.loads((observed / 'figure_verification.json').read_text())
    require(config['seed'] == report['seed'] == 123 and config['model_name'] == report['model'] == model,
            f'{model}: wrong model or seed')
    require(tuple(config['class_names']) == tuple(report['class_order']) == classes, f'{model}: wrong class order')
    require(report['test_dataset_ordered_sha256'] == ordered.hexdigest(), f'{model}: test-set digest mismatch')
    for key, artifact in report['artifacts'].items():
        require(digest(Path(artifact['path'])) == artifact['sha256'], f'{model}: {key} digest mismatch')
    checkpoint = original / 'final_model.pth'
    pointer = subprocess.check_output(['git', 'show', f'HEAD:{checkpoint.as_posix()}'], text=True)
    require(f'oid sha256:{report["artifacts"]["checkpoint"]["sha256"]}\n' in pointer and
            f'size {checkpoint.stat().st_size}\n' in pointer, f'{model}: checkpoint does not match its LFS pointer')

    manifest = [r for r in read_csv(original / 'split_manifest.csv') if r['split'] == 'test']
    expected = [(r['path'].split('/Testing/', 1)[1], r['class_name'], r['class_index']) for r in manifest]
    predictions = read_csv(original / 'test_predictions.csv')
    projections = read_csv(observed / f'fig5_tsne_points_{model}.csv')
    require(len(projections) == len(predictions) == len(expected) == 1600, f'{model}: incorrect row count')
    require([r[0] for r in expected] == actual_paths,
            f'{model}: saved manifest does not match the original ordered test paths')
    require(report['prediction_agreement'] == 1.0 and
            0 <= report['max_probability_difference'] <= report['probability_tolerance'] == 1e-3 and
            0 <= report['mean_probability_difference'] <= report['max_probability_difference'],
            f'{model}: prediction parity or tolerance failed')
    coordinates = []
    for (relative, label, label_index), ref, projected in zip(expected, predictions, projections):
        require(label == classes[int(label_index)] == ref['true_class'] == projected['true_class'] and
                label_index == ref['true_index'] and relative == projected['relative_path'] and
                ref['pred_class'] == projected['pred_class'] == classes[int(ref['pred_index'])],
                f'{model}: CSV row mismatch: {relative}')
        coordinates.append((float(projected['tsne_1']), float(projected['tsne_2'])))
    require(all(math.isfinite(axis) for pair in coordinates for axis in pair)
            and all(statistics.pvariance(axis) > 0 for axis in zip(*coordinates)), f'{model}: invalid t-SNE coordinates')
    settings = report['embedding']
    require(report['feature_dimension'] == 768 and settings['pca']['n_components'] == 50 and
            all(settings['tsne'][k] == v for k, v in dict(n_components=2, perplexity=30, init='pca',
                max_iter=1500, method='barnes_hut', random_state=123, learning_rate='auto').items()),
            f'{model}: invalid recorded features, PCA, or t-SNE settings')

    relative_rows = {p: (label, ref) for (p, label, _), ref in zip(expected, predictions)}
    cases = report['selected_cases']
    require(Counter(c['kind'] for c in cases) == {'correct': 4, 'error': 1} and
            {c['true_class'] for c in cases if c['kind'] == 'correct'} == set(classes) and
            any(c['kind'] == 'error' and c['true_class'] == 'glioma' for c in cases),
            f'{model}: unexpected Grad-CAM selection')
    require(report['gradcam_target_layer'] == layer, f'{model}: wrong attribution layer')
    unique_maps = set()
    for case in cases:
        path = case['relative_path']
        label, ref = relative_rows[path]
        require(case['true_class'] == label and case['predicted_class'] == ref['pred_class'] and
                case['target_layer'] == layer and case['confidence'] == float(ref[f'prob_{ref["pred_class"]}']),
                f'{model}: Grad-CAM case metadata disagrees with saved evaluation: {path}')
        for mode, expected_class in (('predicted', case['predicted_class']), ('true', label)):
            cam = case[f'{mode}_class_cam']
            lo, hi = cam['heatmap_range_before_normalization']
            require(cam['target_class'] == expected_class and cam['activation_shape_nchw'] == [1, 768, 7, 7] and
                    cam['status'] == 'rendered' and 0 <= lo < hi and math.isfinite(hi),
                    f'{model}: nonfinite or degenerate attribution: {path} {expected_class}')
            unique_maps.add((path, expected_class))

    print(f'{model}: strict load and runtime gates completed, checkpoint {report["artifacts"]["checkpoint"]["sha256"]}')
    print(f'{model}: {report["prediction_agreement"]:.0%} top-1 agreement, max abs Δp '
          f'{report["max_probability_difference"]:.12g}, mean abs Δp {report["mean_probability_difference"]:.12g}')
    print(f'{model}: 1600 matched finite coordinate rows, {len(unique_maps)} nondegenerate Grad-CAM maps, '
          f'warnings {report["warnings"]}')
    for figure in (observed / f'fig4_gradcam_{model}.png', observed / f'fig5_tsne_{model}.png'):
        with figure.open('rb') as stream:
            header = stream.read(24)
        require(header[:8] == b'\x89PNG\r\n\x1a\n', f'{figure}: invalid PNG header')
        print(f'{figure.name}: {struct.unpack(">II", header[16:24])}, SHA-256 {digest(figure)}')
