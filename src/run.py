# batch image processing
import json, urllib.request, io, os, sys, time, subprocess
import numpy as np
from PIL import Image
sys.path.insert(0, 'src')
os.environ['ENABLE_AUTO_MODE'] = 'true'
import proc as cleaner
SH, NSH = int(sys.argv[1]), int(sys.argv[2])
job = json.load(open(sys.argv[3]))
UA = {'User-Agent': 'Mozilla/5.0'}
def get(u):
    for k in range(3):
        try: return urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=60).read()
        except Exception:
            if k == 2: raise
            time.sleep(3)
def white(im):
    a = np.asarray(im.convert('L'), dtype=np.int16)
    b = np.concatenate([a[:8].ravel(), a[-8:].ravel(), a[:, :8].ravel(), a[:, -8:].ravel()])
    return round(float((b >= 245).mean()), 3)

def crop_try(im0, bad):
    w, h = im0.size; top, bot = 0, h
    for r in bad:
        y0, y1 = r.y, r.y + r.h
        if y1 < 0.38 * h: top = max(top, y1)
        elif y0 > 0.62 * h: bot = min(bot, y0)
        else: return None
    if top == 0 and bot == h: return None
    top = int(min(h, top + 0.02 * h)); bot = int(max(0, bot - 0.02 * h))
    if bot - top < 0.55 * h: return None
    c = im0.crop((0, top, w, bot))
    regs = cleaner.run_ocr(np.array(c)[:, :, ::-1].copy())
    if any(x.candidate or x.skip_reason.startswith('niepewny') for x in regs): return None
    return c

TAG = os.path.basename(sys.argv[3]).rsplit('.', 1)[0]
os.makedirs(f'out/{TAG}/img', exist_ok=True)
out = {}
OUT = open(f'out/{TAG}/idx_{SH}.jsonl', 'a')
DONE = set()
t0 = time.time()
for n, (a, J) in enumerate(job.items()):
    AP = [] if isinstance(J, list) else J.get('ap', [])
    urls = (J if isinstance(J, list) else J['g'][:8] + AP)[:8]
    if n % NSH != SH or a in DONE: continue
    acc = []; main = None; log = []
    for u in urls:
        if len(acc) >= 5 and main is not None: break
        key = u.rsplit('/', 1)[-1].split('.')[0]
        try:
            raw = get(u); im0 = Image.open(io.BytesIO(raw)).convert('RGB')
            if u in AP and (max(im0.size) < 600 or max(im0.size) / min(im0.size) > 1.8): log.append([key, 'aplus-format']); continue
            if main is None and not acc and not log and white(im0) >= 0.7:
                main = {'u': u, 'k': key, 'w': white(im0), 'mod': False, 'first': True}; acc.insert(0, main); continue
            regs = cleaner.run_ocr(np.array(im0)[:, :, ::-1].copy())
            bad = [r for r in regs if r.candidate or r.skip_reason.startswith('niepewny')]
            w = white(im0)
            if not bad:
                rec = {'u': u, 'k': key, 'w': w, 'mod': False}
            else:
                area = sum(r.w * r.h for r in bad) / (im0.width * im0.height)
                im1 = None
                if True:  # Adrian 19.12: zawsze próbuj usunąć napisy
                    r = cleaner.process(raw, mode='auto')
                    if r.modified and not r.needs_review:
                        im1 = Image.open(io.BytesIO(r.data)).convert('RGB')
                        regs2 = cleaner.run_ocr(np.array(im1)[:, :, ::-1].copy())
                        if any(x.candidate or x.skip_reason.startswith('niepewny') for x in regs2): im1 = None
                if im1 is None:
                    im1 = crop_try(im0, bad)
                    if im1 is None: log.append([key, 'txt', round(area, 3)]); continue
                im1.thumbnail((1200, 1200)); im1.save(f'out/{TAG}/img/{a}__{key}.jpg', quality=82)
                rec = {'u': u, 'k': key, 'w': white(im1), 'mod': True, 'f': f'out/{TAG}/img/{a}__{key}.jpg'}
            if main is None and (rec['w'] >= 0.7 or (not acc and not log and not rec['mod'])):
                main = rec; acc.insert(0, rec)
            else:
                acc.append(rec)
        except Exception as e:
            log.append([key, 'err ' + str(e)[:80]])
    if main is None:
        out[a] = {'ok': False, 'why': 'brak głównego na białym tle', 'n': len(acc), 'log': log}
    else:
        out[a] = {'ok': len(acc) >= 5, 'imgs': acc[:8], 'n': len(acc), 'log': log}
    OUT.write(json.dumps(dict(asin=a, **out[a])) + '\n'); OUT.flush()
    print(n, a, out[a]['n'], out[a]['ok'], round(time.time() - t0), flush=True)

