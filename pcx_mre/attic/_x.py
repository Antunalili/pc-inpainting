import json
import sys

p = r'c:\Users\86134\AppData\Roaming\Code\User\workspaceStorage\473b77092d5be87efd7a3bec89567c86\GitHub.copilot-chat\transcripts\cbccddf4-d636-441f-9d72-cbc216fee8ab.jsonl'

users = []
with open(p, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if not line:
            continue
        try:
            d = json.loads(line)
        except Exception:
            continue
        if d.get('role') == 'user' or d.get('type') == 'user':
            users.append(d)

print('user records', len(users))
for d in users[-3:]:
    txt = json.dumps(d, ensure_ascii=False)
    print('---- len', len(txt))
    print(txt[:200])
