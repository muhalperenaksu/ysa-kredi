from pathlib import Path
import json
p=Path(__file__).parent
t=(p/'demo_sablon.html').read_text(encoding='utf-8')
model=(p/'model.json').read_text(encoding='utf-8')
example=json.dumps((p/'demo_girdi.csv').read_text(encoding='utf-8'))
(p/'Canli-Demo.html').write_text(t.replace('__MODEL__',model).replace('__EXAMPLE__',example),encoding='utf-8')

