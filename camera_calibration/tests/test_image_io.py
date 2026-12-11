"""Splitting must preserve originals and previous pairs when storage fails."""

from pathlib import Path
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from stereo_calibration import image_io


def arguments(tmp_path, **overrides):
    return SimpleNamespace(**{
        'input': str(tmp_path / 'input'), 'left_output': str(tmp_path / 'left'),
        'right_output': str(tmp_path / 'right'), 'split_x': None, 'swap': False,
        'overwrite': False, **overrides,
    })


def test_split_is_lossless_and_existing_pairs_are_skipped(tmp_path):
    source = tmp_path / 'input'
    source.mkdir()
    image = np.arange(60 * 80 * 3, dtype=np.uint8).reshape(60, 80, 3)
    assert cv2.imwrite(str(source / 'frame.png'), image)
    original = (source / 'frame.png').read_bytes()
    args = arguments(tmp_path)
    assert image_io.crop_images(args) == 0
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / 'left/frame.png')), image[:, :40])
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / 'right/frame.png')), image[:, 40:])
    args.swap = True
    assert image_io.crop_images(args) == 0
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / 'left/frame.png')), image[:, :40])
    args.overwrite = True
    assert image_io.crop_images(args) == 0
    np.testing.assert_array_equal(cv2.imread(str(tmp_path / 'left/frame.png')), image[:, 40:])
    assert (source / 'frame.png').read_bytes() == original


@pytest.mark.parametrize('alias', ['input', 'outputs', 'symlink'])
def test_output_directory_aliases_are_rejected_before_writing(tmp_path, alias):
    source = tmp_path / 'input'
    source.mkdir()
    assert cv2.imwrite(str(source / 'frame.png'), np.zeros((30, 40, 3), np.uint8))
    original = (source / 'frame.png').read_bytes()
    args = arguments(tmp_path, overwrite=True)
    if alias == 'input':
        args.left_output = args.input
    elif alias == 'outputs':
        args.right_output = args.left_output
    else:
        (tmp_path / 'linked').symlink_to(source, target_is_directory=True)
        args.left_output = str(tmp_path / 'linked')
    assert image_io.crop_images(args) == 1
    assert (source / 'frame.png').read_bytes() == original
    assert not (tmp_path / 'right').exists()


def test_duplicate_stems_cannot_overwrite_a_pair(tmp_path):
    source = tmp_path / 'input'
    source.mkdir()
    for suffix in ('png', 'jpg'):
        assert cv2.imwrite(str(source / f'frame.{suffix}'), np.zeros((30, 40, 3), np.uint8))
    assert image_io.crop_images(arguments(tmp_path, overwrite=True)) == 1
    assert not (tmp_path / 'left').exists()


@pytest.mark.parametrize('failure', ['encode', 'publish'])
@pytest.mark.parametrize('existing', [False, True])
def test_failed_pair_preserves_previous_outputs(tmp_path, monkeypatch, failure, existing):
    left, right = tmp_path / 'left.png', tmp_path / 'right.png'
    old_left, old_right = b'original left', b'original right'
    if existing:
        left.write_bytes(old_left)
        right.write_bytes(old_right)
    write, replace = cv2.imwrite, image_io.os.replace
    calls = 0

    def fail_encode(path, image):
        nonlocal calls
        calls += 1
        return False if calls == 2 else write(path, image)

    def fail_publish(source, target):
        if Path(target) == right:
            raise OSError('simulated storage failure')
        return replace(source, target)

    if failure == 'encode':
        monkeypatch.setattr(image_io.cv2, 'imwrite', fail_encode)
    else:
        monkeypatch.setattr(image_io.os, 'replace', fail_publish)
    image = np.zeros((30, 40, 3), np.uint8)
    with pytest.raises(OSError):
        image_io.write_pair(left, right, image, image)
    if existing:
        assert left.read_bytes() == old_left
        assert right.read_bytes() == old_right
    else:
        assert not left.exists() and not right.exists()
    assert not list(tmp_path.glob('.pair-*'))
