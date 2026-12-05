"""Fresh validation, freeze and TEST scoring in a temporary directory; runtime quantities are host dependent."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import evaluate

h=evaluate.HERE
with TemporaryDirectory() as scratch:
    dest=Path(scratch)
    (dest/'acquisitions').symlink_to(h/'acquisitions',target_is_directory=True)
    for name in ('ridge','mlp30'):
        (dest/(name+'.npz')).symlink_to(h/(name+'.npz'))
    evaluate.HERE=dest
    for split in ('VAL','TEST'):
        evaluate.main(split)
        old=json.loads((h/(split+'.json')).read_text());new=json.loads((dest/(split+'.json')).read_text())
        old.pop('timing');new.pop('timing')
        assert old==new and (h/(split+'-frames.csv')).read_bytes()==(dest/(split+'-frames.csv')).read_bytes()
    assert (dest/'validation-decision.json').read_bytes()==(h/'validation-decision.json').read_bytes()
(h/'scoring-repeat.json').write_text(json.dumps(dict(validation_decision=True,validation_quality_and_geometry=True,
    test_quality_and_geometry=True,all_frame_CSV=True,excluded='runtime timing distribution'),indent=2)+'\n')
