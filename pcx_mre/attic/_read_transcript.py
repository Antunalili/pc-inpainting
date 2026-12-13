import json
import sys

p = r'c:\Users\86134\AppData\Roaming\Code\User\workspaceStorage\473b77092d5be87efd7a3bec89567c86\GitHub.copilot-chat\transcripts\cbccddf4-d636-441f-9d72-cbc216fee8ab.jsonl'

recs = []
with open(p, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            recs.append(json.loads(line))
        except Exception:
            pass

users = [d for d in recs if d['type'] == 'user.message']
print('user messages', len(users))
txt = users[-1]['data'].get('content', '')
print('len', len(txt))
with open('_p8_spec.txt', 'w', encoding='utf-8') as f:
    f.write(txt)
print(txt[:4000])
