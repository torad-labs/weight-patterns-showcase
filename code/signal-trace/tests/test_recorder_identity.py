"""The recorder's identity up to its library folder: one digest for the file here and its copy for another machine, another for any other byte."""
import hashlib, json
from pathlib import Path

import pytest

from pipeline.acquisition import recorder_identity as identity

RECORDER = Path(__file__).resolve().parents[1]/'recorder'/'observe-stream'
RECORD = RECORDER.with_name('observe-stream.identity.json')


def moved(data, to=b'/workspace/engine/lib'):
    """The copy box-engine.sh makes: the library folder's name rewritten in place, padded to its length."""
    at, length = identity.library_folder_span(data)
    assert len(to) <= length
    return data[:at] + to + b'\0'*(length - len(to)) + data[at + length:]


def digest(tmp_path, data, name='copy'):
    (tmp_path/name).write_bytes(data)
    return identity.without_library_folder(tmp_path/name)


def test_the_copy_for_another_machine_is_the_same_program(tmp_path):
    here = RECORDER.read_bytes()
    there = moved(here)
    assert hashlib.sha256(here).digest() != hashlib.sha256(there).digest()
    assert digest(tmp_path, there) == identity.without_library_folder(RECORDER)


def test_only_the_library_folder_is_masked(tmp_path):
    here = RECORDER.read_bytes()
    at, length = identity.library_folder_span(here)
    assert here[at:at + length].endswith(b'llama-cpp-build') and here[at + length] == 0
    whole = identity.without_library_folder(RECORDER)
    for place in (0x40, at - 1, at + length + 1, len(here)//2, len(here) - 1):   # a header byte, the bytes beside the name, the code, the last byte
        other = bytearray(moved(here))
        other[place] ^= 1
        assert digest(tmp_path, bytes(other)) != whole, place


def test_a_name_with_other_bytes_after_it_is_another_file(tmp_path):
    here = RECORDER.read_bytes()
    at, length = identity.library_folder_span(here)
    short = bytearray(moved(here))
    short[at + length - 1] = ord('x')            # inside the old name's bytes, past the new name's terminator
    assert digest(tmp_path, bytes(short)) != identity.without_library_folder(RECORDER)


def test_the_committed_record_is_of_the_recorder_here():
    kept = json.loads(RECORD.read_text())
    assert kept['sha256'] == hashlib.sha256(RECORDER.read_bytes()).hexdigest()
    assert kept['sha256_without_library_folder'] == identity.without_library_folder(RECORDER)


@pytest.mark.parametrize('data', [b'', b'not an ELF file at all' * 8, b'\x7fELF\x01\x01' + b'\0'*80, b'\x7fELF\x02\x02' + b'\0'*80])
def test_what_cannot_be_read_exactly_raises(tmp_path, data):
    with pytest.raises(identity.NotRead):
        digest(tmp_path, data)


def test_a_file_with_no_library_folder_or_two_raises(tmp_path):
    here = bytearray(RECORDER.read_bytes())
    phoff = int.from_bytes(here[32:40], 'little'); phnum = int.from_bytes(here[56:58], 'little')
    start = next(int.from_bytes(here[phoff + i*56 + 8:phoff + i*56 + 16], 'little') for i in range(phnum) if int.from_bytes(here[phoff + i*56:phoff + i*56 + 4], 'little') == identity.PT_DYNAMIC)
    tags = {}
    at = start
    while (tag := int.from_bytes(here[at:at + 8], 'little', signed=True)) != identity.DT_NULL:
        tags.setdefault(tag, at); at += 16
    none = bytearray(here); none[tags[identity.DT_RUNPATH]:tags[identity.DT_RUNPATH] + 8] = (0x6ffffef5).to_bytes(8, 'little')   # another tag in its place
    with pytest.raises(identity.NotRead, match='no DT_RUNPATH'):
        digest(tmp_path, bytes(none))
    needed = next(a for t, a in tags.items() if t == 1)                                                                           # a DT_NEEDED made a DT_RPATH
    two = bytearray(here); two[needed:needed + 8] = identity.DT_RPATH.to_bytes(8, 'little')
    with pytest.raises(identity.NotRead, match='2 library folders'):
        digest(tmp_path, bytes(two))
