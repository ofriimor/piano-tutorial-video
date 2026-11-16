"""Build the compact Salamander piano pack: Ogg Vorbis, trimmed tails, JSON index."""
import json, os, re, subprocess, sys
import numpy as np, soundfile as sf
src, dst = sys.argv[1], sys.argv[2]
os.makedirs(dst, exist_ok=True)
NAMES = {'C':0,'C#':1,'D#':3,'F#':6,'A':9}
LAYERS = {1:20, 4:40, 7:53, 9:68, 11:84, 13:100, 14:108, 16:124}   # layer -> representative velocity
tune = {}
for line in open(os.path.join(src,'Data/tune_ret.txt')):
    m = re.match(r'#define \$TUNE(\d+)\s+(-?\d+)', line)
    if m: tune[int(m.group(1))] = int(m.group(2))
def midi(name):
    m = re.match(r'([A-G]#?)(\d)', name); return 12*(int(m.group(2))+1)+NAMES[m.group(1)]
centers = sorted({midi(re.match(r'([A-G]#?\d)v', f).group(1)) for f in os.listdir(os.path.join(src,'Samples')) if re.match(r'[A-G]#?\dv\d+\.flac', f)})
index = {"sample_rate": 48000, "notes": [], "release": {}}
def enc(x, sr, out):
    tmp = out + '.wav'; sf.write(tmp, x, sr, subtype='PCM_24')
    subprocess.run(['ffmpeg','-y','-v','error','-i',tmp,'-c:a','libvorbis','-q:a','6',out], check=True); os.remove(tmp)
for ci, c in enumerate(centers, 1):
    for L, rv in LAYERS.items():
        name = [k for k,v in NAMES.items() if v==c%12][0] + str(c//12-1)
        x, sr = sf.read(os.path.join(src,'Samples',f'{name}v{L}.flac'), dtype='float32')
        e = np.sqrt((x**2).mean(1)); pk = e.max()
        end = min(len(x), int(np.where(e > pk*10**(-62/20))[0][-1]) + sr//10)
        x = x[:end].copy(); f = min(len(x)//4, int(0.4*sr))
        x[-f:] *= np.linspace(1,0,f,dtype=np.float32)[:,None]**2
        fn = f'n{c}_v{L}.ogg'; enc(x, sr, os.path.join(dst, fn))
        index["notes"].append({"center": c, "layer": L, "vel": rv, "tune_cents": tune.get(ci,0), "file": fn, "seconds": round(len(x)/sr,2)})
    print('note', c, flush=True)
for k in range(1, 89):
    p = os.path.join(src,'Samples',f'rel{k}.flac')
    if os.path.exists(p):
        x, sr = sf.read(p, dtype='float32'); fn = f'rel{20+k}.ogg'; enc(x, sr, os.path.join(dst, fn)); index["release"][str(20+k)] = fn
json.dump(index, open(os.path.join(dst,'index.json'),'w'), indent=1)
print('done')
