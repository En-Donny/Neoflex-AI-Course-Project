"""Verify the frozen v1.0 snapshot. Python 3.9+, no dependencies."""
from pathlib import Path
import hashlib, json, re
from collections import Counter
base = Path(__file__).resolve().parent

def read(name):
    return (base / name).read_text(encoding='utf-8')

def check(ok, item):
    if not ok:
        raise ValueError(item)

docs = json.loads(read('manifest.json'))['documents']
ids = {d['doc_id'] for d in docs}
check(len(ids) == len(docs) == 50, 'doc_id')
check({f.stem for f in (base/'documents').glob('*.txt')} == ids, 'documents')
sections = {}
active = Counter()
for d in docs:
    k = d['doc_id']
    s = read(d['path'])
    check(k == d['code']+'_v'+str(d['revision']), k)
    check(hashlib.sha256(s.encode()).hexdigest() == d['sha256'], k)
    check(not re.search(r'expected_|fixture_id|T0\d\d\b|R0\d-|SC-\d+|VIN-DEMO|state_json',s),k)
    check(set(d['related']) <= ids-{k}, k)
    for field in ('replaces','replaced_by'):
        if field in d:
            check(d[field] in ids and d[field]!=k,k)
    if d['status']=='active':
        active[d['code']] += 1
    for n,sec in enumerate(d['sections'],1):
        a,b = sec['start'],sec['end']
        sid = sec['section_id']
        check(sid not in sections and sid==f'{k}#s{n}',sid)
        check(s[a:b].startswith(f"§{n}. {sec['heading']}\n") and b<=len(s),sid)
        sections[sid] = s[a:b]
check(len(active)==47 and max(active.values())==1,'active')
check(len(sections) == 215, 'section count')
links = []
if (base / 'fixture_map.json').is_file():
    links = json.loads(read('fixture_map.json'))
    check(len(links)==len({t['fixture_id'] for t in links})==24,'fixtures')
    for t in links:
        check(t['section_ids'] and all(i in sections and i.startswith(t['doc_id']+'#') for i in t['section_ids']),t)
for sid,terms in {
'G-12_v3#s4':['износ','техническое заключение','центральная гарантийная служба'],
'G-12_v3#s7':['обещать','окончательно отказывать'],
'E-04_v1#s2':['5 000'], 'E-04_v2#s2':['письменного согласования'],
'S-03_v1#s3':['доступности','руководителя сервиса'], 'C-09_v1#s5':['такси','подтверждающие расходы'],
'W-08_v1#s2':['5 рабочих дней'], 'W-08_v1#s6':['журнал ошибки','номер обращения'],
'G-21_v1#s4':['документально установленной связи'], 'G-21_v1#s5':['технический запрос','приложить диагностику'],
'TR-01_v1#s1':['к клиентам не применяется'], 'TB-A-17_v1#s1':['1000–1500 включительно'],
'TB-A-17_v1#s2':['журнал диагностики','направить техзапрос'],
'W-14_v1#s3':['обязателен'], 'W-14_v1#s8':['заверенная копия','актом об утрате','письменным разрешением']
}.items():
    check(all(t in sections[sid] for t in terms),sid)
print('OK:',len(ids),'documents,',len(sections),'sections,',len(links),'fixtures,',sum(len(d['related']) for d in docs),'links')
