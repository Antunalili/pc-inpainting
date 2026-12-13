import json

d = json.load(open(r'C:\Users\86134\Desktop\code\forget project\pcx_mre\_pc_alpha_sweep.json'))
res = d['results']
print('alpha T   r2            ratio          e1pct         gap        eout')
for a in res:
    for T in res[a]:
        m = res[a][T]['median']
        print('%-4s %-3s %.10f  %.10f  %.6f  %.6f  %.6f' % (
            a, T, m['r2_forward'], m['gW1'] / m['gW2'],
            100 * m['e1_share'], m['gap_h2'], m['e_out_rms']))

print()
print('count cells with best-seed > C1:')
n = 0
for a in res:
    for T in res[a]:
        best = max(x['r2_forward'] for x in res[a][T]['runs'])
        if best > d['controls']['C1']:
            n += 1
            print('  alpha=%s T=%s best=%.4f' % (a, T, best))
print('  total:', n)

print()
print('alpha>0 cells:', sum(1 for a in res if float(a) > 0) * len(res['0.0']))
