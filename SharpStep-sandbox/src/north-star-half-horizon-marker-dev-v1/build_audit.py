"""Меняет в независимой сверке ровно проверяемую рабочую координату и её численное условие."""
from pathlib import Path
H=Path(__file__).resolve().parent
source=(H.parent/'north-star-actor-time-marker-native-dev-v1/audit_case.py').read_text()
a="                if arm=='hold':expected=current"
b="""                # Проверяем на каждой камере действительную среднюю поправку, даже если она не выбрана.
                half=current+.5*change
                np.testing.assert_allclose(a['half_uv'],half,atol=1e-5,rtol=0)
                if arm=='hold':expected=current
                if arm=='half':expected=half"""
assert source.count(a)==1
(H/'audit_case.py').write_text(source.replace(a,b))
