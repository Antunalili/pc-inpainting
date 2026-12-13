import sys, platform, traceback

lines = ['python %s' % sys.version.replace('\n', ' '), 'exe %s' % sys.executable]
for mod in ('numpy', 'torch', 'scipy'):
    try:
        m = __import__(mod)
        lines.append('%s %s' % (mod, getattr(m, '__version__', '?')))
    except Exception as e:
        lines.append('%s MISSING (%s)' % (mod, e))

try:
    import torch
    lines.append('torch threads %d' % torch.get_num_threads())
    a = torch.zeros(3, requires_grad=True)
    (a ** 2).sum().backward()
    lines.append('autograd ok grad=%s' % a.grad.tolist())
except Exception:
    lines.append(traceback.format_exc())

with open('_p8_env.txt', 'w', encoding='utf-8') as f:
    f.write('\n'.join(lines) + '\n')
print('\n'.join(lines))
