"""Build the input folder of one benchmark and one channel from the MFAD release.

Reads a split file (splits_neighbor_day_benchmark.csv or splits_allrunning_crossday.csv), takes the part of each take
given in use_seconds (first 60 s of a 180-s cnt take, the whole of a 20-s ind take), resamples it from 44.1 kHz to
11.025 kHz with an ideal (FFT) low-pass filter, and writes 16-bit mono WAV files and dataset.csv, as read by
mfad_baselines.py.

Usage:
    python scripts/prepare_inputs.py --mfad /path/to/MFAD_v1 --split splits_neighbor_day_benchmark.csv --channel CH2 --out work/nd/CH2
"""
import argparse, csv, os, wave
import numpy as np

GAIN = {'shotgun': 1.0, 'zoom': 16.0}   # Zoom channels are about 24 dB quieter; a fixed gain keeps 16-bit resolution


def read_wav(path, seconds):
    with wave.open(path) as w:
        fs, sw, nch = w.getframerate(), w.getsampwidth(), w.getnchannels()
        raw = w.readframes(int(seconds * fs))
    if sw == 3:
        a = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        x = a[:, 0] | (a[:, 1] << 8) | (a[:, 2] << 16)
        x = np.where(x >= 1 << 23, x - (1 << 24), x) / 2 ** 23
    elif sw == 2:
        x = np.frombuffer(raw, '<i2') / 2 ** 15
    else:
        raise ValueError(f'unsupported sample width {sw} in {path}')
    if nch > 1:
        x = x.reshape(-1, nch)[:, 0]
    return fs, x


def resample_fft(x, factor):
    m = len(x) // factor
    return np.fft.irfft(np.fft.rfft(x)[: m // 2 + 1], m) * (m / len(x))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--mfad', required=True, help='folder where the MFAD ZIP files were extracted')
    ap.add_argument('--split', required=True, help='split file (in the MFAD folder or a path)')
    ap.add_argument('--channel', required=True, help='CH1-CH3 (shotgun) or ZCH1-ZCH4 (Zoom H3-VR)')
    ap.add_argument('--out', required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    split = a.split if os.path.exists(a.split) else os.path.join(a.mfad, a.split)
    rows = [r for r in csv.DictReader(open(split, encoding='utf-8')) if r['channel'] == a.channel]
    if not rows:
        raise SystemExit(f'no rows for channel {a.channel}')
    out_rows = []
    for r in rows:
        t0, t1 = (float(v) for v in r['use_seconds'].split('-'))
        fs, x = read_wav(os.path.join(a.mfad, r['path']), t1)
        x = x[int(t0 * fs):]
        y = resample_fft(x, 4) * GAIN['zoom' if a.channel.startswith('Z') else 'shotgun']
        name = os.path.basename(r['path'])
        with wave.open(os.path.join(a.out, name), 'wb') as w:
            w.setnchannels(1); w.setsampwidth(2); w.setframerate(fs // 4)
            w.writeframes(np.clip(np.round(y * 32767), -32768, 32767).astype('<i2').tobytes())
        out_rows.append([name, r['role'], r['label'], r['device'], r['take'], r['recording_mode'], r['recording_date'], r['path']])
    with open(os.path.join(a.out, 'dataset.csv'), 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f); w.writerow(['file', 'role', 'label', 'device', 'rep', 'mode', 'date', 'source']); w.writerows(out_rows)
    print(f'{len(out_rows)} files written to {a.out}')


if __name__ == '__main__':
    main()
