import csv

with open('results/eg_calibration/attack_normalized.csv') as f:
    rows = list(csv.DictReader(f))

for r1 in [0, 10, 20, 25, 30, 40, 50, 60, 70, 80, 90, 99]:
    r = [x for x in rows if int(x['r1']) == r1]
    n = len(r)
    if n == 0:
        continue
    t_last = float(r[-1]['t_ms'])
    a_last = float(r[-1]['amplitude_norm'])
    # Show amplitude at key fractions
    pts = []
    for frac in [0.0, 0.1, 0.2, 0.3, 0.5, 0.7, 0.9, 1.0]:
        idx = min(int(frac * (n - 1)), n - 1)
        pts.append(float(r[idx]['amplitude_norm']))
    # Show resolution info
    if t_last < 10:
        res_info = f"FULL RES ({n} samples)"
    else:
        res_info = f"1ms res"
    print(f"R1={r1:3d}: {n:6d} pts, dur={t_last:.1f}ms, {res_info}, amp@[0,10,20,30,50,70,90,100%] = {' '.join(f'{v:.3f}' for v in pts)}")
