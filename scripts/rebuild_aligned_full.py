"""Rebuild the full aligned recordings ("aligned_full") from the MFAD takes.

The takes of a recording are consecutive, non-overlapping segments of one recording that was aligned across the
shotgun and Zoom microphones. Concatenating takes 1..N of every channel and interleaving the channels gives one
multichannel WAV per recording and microphone (shotgun: CH1-CH3, 16 bit; Zoom: W, Y, Z, X, 24 bit; 44.1 kHz).

Usage:
    python scripts/rebuild_aligned_full.py --mfad /path/to/MFAD_v1 --out aligned_full
    python scripts/rebuild_aligned_full.py --mfad /path/to/MFAD_v1 --out aligned_full --only case2_20260115_cnt_anomaly_09
Output names: <sg|zoom>_<condition_id>_full_<seconds>s.wav, e.g. sg_case1_20260115_cnt_all_full_1800s.wav
"""
import argparse, csv, os, wave
from collections import defaultdict
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mfad', required=True, help='folder where the MFAD ZIP files were extracted (with metadata.csv)')
    ap.add_argument('--out', required=True)
    ap.add_argument('--only', nargs='*', help='condition ids to rebuild (default: all)')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    groups = defaultdict(list)
    for r in csv.DictReader(open(os.path.join(a.mfad, 'metadata.csv'), encoding='utf-8')):
        if a.only and r['condition_id'] not in a.only:
            continue
        mic = 'sg' if r['microphone'].startswith('shotgun') else 'zoom'
        groups[(mic, r['condition_id'])].append(r)
    for (mic, cid), rows in sorted(groups.items()):
        chans = sorted({r['channel'] for r in rows}, key=lambda c: int(c[-1]))
        takes = sorted({int(r['take']) for r in rows})
        path = {(r['channel'], int(r['take'])): os.path.join(a.mfad, r['path']) for r in rows}
        missing = [(c, t) for c in chans for t in takes if (c, t) not in path]
        if missing:
            raise SystemExit(f'{mic} {cid}: missing takes {missing}')
        with wave.open(path[(chans[0], takes[0])]) as w0:
            fs, sw = w0.getframerate(), w0.getsampwidth()
        total = 0; tmp = os.path.join(a.out, f'{mic}_{cid}_full.tmp.wav')
        with wave.open(tmp, 'wb') as out:
            out.setnchannels(len(chans)); out.setsampwidth(sw); out.setframerate(fs)
            for t in takes:
                data = []
                for c in chans:
                    with wave.open(path[(c, t)]) as w:
                        if (w.getframerate(), w.getsampwidth(), w.getnchannels()) != (fs, sw, 1):
                            raise SystemExit(f'unexpected format in {path[(c, t)]}')
                        data.append(np.frombuffer(w.readframes(w.getnframes()), np.uint8).reshape(-1, sw))
                n = min(len(d) for d in data)
                if any(len(d) != n for d in data):
                    raise SystemExit(f'{mic} {cid} take {t}: channels differ in length')
                out.writeframes(np.stack([d[:n] for d in data], 1).tobytes()); total += n
        name = os.path.join(a.out, f'{mic}_{cid}_full_{round(total / fs)}s.wav')
        os.replace(tmp, name)
        print(os.path.basename(name), f'{len(chans)} ch, {len(takes)} takes, {total / fs:.1f} s', flush=True)


if __name__ == '__main__':
    main()
