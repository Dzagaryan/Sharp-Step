"""Сериализация numpy.bool_ из замороженного физического оценщика."""
import json,sys
from pathlib import Path
import fixed_rays as impl
impl.cv2.setNumThreads(1)
data={c['route']:{a:impl.run(c,a) for a in impl.D['arms']} for c in impl.D['clips'] if not c['repeat']}
Path(sys.argv[1]).write_text(json.dumps(data,sort_keys=True,allow_nan=False,default=lambda scalar:scalar.item())+'\n')
