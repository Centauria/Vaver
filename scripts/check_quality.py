import csv

with open('results/eg_calibration/attack_hilbert_hw.csv') as f:
    rows = list(csv.DictReader(f))

for r1 in [10, 40, 70, 99]:
    r = [x for x in rows if int(x['r1']) == r1]
    vals = []
    for t_ms in [0, 5, 10, 20, 50, 100, 200, 500, 1000, 2000]:
        idx = int(t_ms)
        if idx < len(r):
            env = float(r[idx]['envelope'])
            vals.append(f'{t_ms}ms={env:.4f}')
    print(f'R1={r1}: ' + '  '.join(vals))
