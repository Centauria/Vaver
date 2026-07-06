import csv

with open('results/eg_calibration/attack_envelope_compare.csv') as f:
    rows = list(csv.DictReader(f))

for r1 in [25, 30, 40, 70, 99]:
    r1_rows = [r for r in rows if int(r['r1']) == r1]
    print(f'\nR1={r1}:')
    header = f"  {'t_ms':>6}  {'HW':>8}  {'SIM':>8}  {'H/S':>7}"
    print(header)
    for t_ms in [0, 5, 10, 20, 50, 100, 150, 200, 300, 500, 750, 1000, 1500, 2000]:
        idx = int(t_ms / 1000 * 44100)
        if idx < len(r1_rows):
            r = r1_rows[idx]
            hw = float(r['hw_envelope'])
            sim = float(r['sim_envelope'])
            ratio = hw / max(sim, 1e-10) if sim > 1e-10 else float('inf')
            print(f"  {t_ms:5d}   {hw:+.4f}   {sim:+.4f}   {ratio:7.3f}")
