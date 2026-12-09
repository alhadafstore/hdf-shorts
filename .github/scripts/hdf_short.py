#!/usr/bin/env python3
"""يصمم شورت منتج لمتجر الهدف: صور المنتج + نصوص + تعليق صوتي + موسيقى → short.mp4 (1080x1920)."""
import json, os, re, sys, subprocess, urllib.request, wave, asyncio, shutil
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, '..', '..'))
FPS = 30


def sh(*a):
    subprocess.run(a, check=True)


def dl(url, path):
    if not re.match(r'^https://cdn\.(salla\.sa|pixabay\.com|files\.salla\.network)/', url):
        raise SystemExit('رابط صورة غير مسموح: ' + url)
    req = urllib.request.Request(url, headers={'User-Agent': 'Mozilla/5.0'})
    with urllib.request.urlopen(req, timeout=60) as r, open(path, 'wb') as f:
        f.write(r.read())


def prep_image(src, dst):
    """يقص الخلفية البيضاء (لو موجودة) ويرجّع هل الصورة مقصوصة."""
    im = Image.open(src).convert('RGB')
    im.thumbnail((1400, 1400))
    w, h = im.size
    a = np.asarray(im).astype(int)
    corners = [a[2, 2], a[2, w - 3], a[h - 3, 2], a[h - 3, w - 3]]
    white = all(c.min() >= 238 for c in corners)
    if not white:
        im.save(dst.replace('.png', '.jpg'), quality=92)
        return os.path.basename(dst.replace('.png', '.jpg')), False
    near = (a.min(axis=2) >= 240)
    canvas = Image.fromarray((near * 255).astype('uint8')).copy()
    for p in [(0, 0), (w - 1, 0), (0, h - 1), (w - 1, h - 1), (w // 2, 0), (w // 2, h - 1), (0, h // 2), (w - 1, h // 2)]:
        if canvas.getpixel(p) == 255:
            ImageDraw.floodfill(canvas, p, 128)
    bg = (np.asarray(canvas) == 128)
    if bg.mean() < 0.05:
        im.save(dst.replace('.png', '.jpg'), quality=92)
        return os.path.basename(dst.replace('.png', '.jpg')), False
    alpha = Image.fromarray(((~bg) * 255).astype('uint8')).filter(ImageFilter.GaussianBlur(1.2))
    im.putalpha(alpha)
    bbox = alpha.getbbox()
    if bbox:
        im = im.crop(bbox)
    im.save(dst)
    return os.path.basename(dst), True


def make_voice(spec, work):
    """الصوت: ملف jobs/<rid>.wav من n8n (Gemini)، وإلا Edge TTS كبديل."""
    rid = spec['rid']
    out = os.path.join(work, 'voice_raw.wav')
    j = os.path.join(ROOT, 'jobs', rid + '.wav')
    if os.path.exists(j):
        shutil.copy(j, out)
        print('voice: gemini')
    else:
        text = ' '.join(spec['lines'])
        mp3 = os.path.join(work, 'voice.mp3')
        sh('edge-tts', '--voice', 'ar-SA-HamedNeural', '--rate', '+6%', '--text', text, '--write-media', mp3)
        sh('ffmpeg', '-y', '-loglevel', 'error', '-i', mp3, '-ac', '1', '-ar', '24000', out)
        print('voice: edge')
    v = os.path.join(work, 'voice.wav')
    sh('ffmpeg', '-y', '-loglevel', 'error', '-i', out, '-af',
       'silenceremove=start_periods=1:start_threshold=-45dB,areverse,silenceremove=start_periods=1:start_threshold=-45dB,areverse', v)
    return v


def duration(path):
    return float(subprocess.check_output(['ffprobe', '-v', 'error', '-show_entries', 'format=duration', '-of', 'csv=p=0', path]).decode().strip())


def silences(path):
    r = subprocess.run(['ffmpeg', '-hide_banner', '-i', path, '-af', 'silencedetect=noise=-32dB:d=0.2', '-f', 'null', '-'],
                       capture_output=True, text=True)
    s = [float(x) for x in re.findall(r'silence_start: ([0-9.]+)', r.stderr)]
    e = [float(x) for x in re.findall(r'silence_end: ([0-9.]+)', r.stderr)]
    return list(zip(s, e))


def timing(lines, vdur, sil, offset=0.4, tail=2.4):
    """حدود المشاهد: نسبة طول كل سطر من النص، وتلتصق بأقرب وقفة في الصوت."""
    L = [max(1, len(x)) for x in lines]
    tot = sum(L)
    bounds, acc = [0.0], 0
    mids = [(a + b) / 2 for a, b in sil]
    for k in range(len(L) - 1):
        acc += L[k]
        est = vdur * acc / tot
        near = [m for m in mids if abs(m - est) < 1.2 and m > bounds[-1] + 0.8]
        bounds.append(min(near, key=lambda m: abs(m - est)) if near else est)
    bounds.append(vdur)
    T = []
    for k in range(len(L)):
        a = 0 if k == 0 else bounds[k] + offset
        b = bounds[k + 1] + offset if k < len(L) - 1 else vdur + offset + tail
        T.append([round(a, 3), round(b, 3)])
    return T


def music(path, dur, cuts):
    sr = 44100; n = int(sr * dur); out = np.zeros(n); rng = np.random.default_rng(7)

    def add(sig, start, g=1):
        i = int(start * sr); j = min(n, i + len(sig))
        if 0 <= i < n:
            out[i:j] += g * sig[:j - i]
    beat = 60 / 112; bar = beat * 4
    prog = [[220, 261.63, 329.63], [174.61, 220, 261.63], [261.63, 329.63, 392], [196, 246.94, 293.66]]
    k = 0; x = 0
    while x < dur:
        ch = prog[k % 4]; L = int(bar * sr); bt = np.arange(L) / sr
        env = np.minimum(1, bt * 3) * np.minimum(1, (bar - bt) * 3)
        add(sum(np.sin(2 * np.pi * f * bt) + .3 * np.sin(4 * np.pi * f * bt) for f in ch) * env * .06, x)
        for s in range(8):
            f = ch[s % 3] * 2; pl = int(.25 * sr); pt = np.arange(pl) / sr
            add(np.sin(2 * np.pi * f * pt) * np.exp(-pt * 14) * .08, x + s * beat / 2)
        x += bar; k += 1
    kt = np.arange(int(.3 * sr)) / sr
    kick = np.sin(2 * np.pi * (45 + 70 * np.exp(-kt * 35)) * kt) * np.exp(-kt * 10)
    hat = rng.standard_normal(int(.05 * sr)) * np.exp(-np.arange(int(.05 * sr)) / sr * 90) * .12
    x = bar
    while x < dur:
        add(kick, x, .55); add(hat, x + beat / 2); x += beat
    for s in cuts:
        L = int(.4 * sr); nz = rng.standard_normal(L); y = np.zeros(L); a = 0
        for i in range(L):
            c = 0.03 + 0.3 * (i / L); a = a + c * (nz[i] - a); y[i] = a
        add(y * np.sin(np.pi * np.arange(L) / L) ** 2 * .9, s - .25)
    out = out / max(1e-9, np.max(np.abs(out))) * .9
    fi = int(.4 * sr); out[:fi] *= np.linspace(0, 1, fi); fo = int(1.5 * sr); out[-fo:] *= np.linspace(1, 0, fo)
    w = wave.open(path, 'wb'); w.setnchannels(1); w.setsampwidth(2); w.setframerate(sr)
    w.writeframes((out * 32767).astype(np.int16).tobytes()); w.close()


def build_background(T, vid, clips, work, dur):
    """خلفية الفيديو: لقطات استخدام حقيقية في مشاهدها، ولون فاتح في باقي المشاهد."""
    N = int(round(dur * FPS))
    cuts = [int(round(a * FPS)) for a, b in T] + [N]
    starts = cuts[:-1][:]
    ends = cuts[1:][:]
    for k in range(len(T)):          # لقطة الفيديو تمتد شوي داخل المشهد اللي بعده عشان الانتقال يكون ناعم
        if vid[k] and k + 1 < len(T) and not vid[k + 1]:
            ext = min(int(0.45 * FPS), ends[k + 1] - starts[k + 1] - 1)
            ends[k] += ext; starts[k + 1] += ext
    segs = []
    for k in range(len(T)):
        n = ends[k] - starts[k]
        if n <= 0:
            continue
        d = n / FPS
        out = os.path.join(work, 'seg%02d.mp4' % k)
        if vid[k] and clips.get(k):
            sh('ffmpeg', '-y', '-loglevel', 'error', '-stream_loop', '-1', '-ss', '0.4', '-i', clips[k], '-t', '%.4f' % d, '-an',
               '-vf', 'scale=1080:1920:force_original_aspect_ratio=increase,crop=1080:1920,fps=%d,eq=saturation=1.06:contrast=1.03' % FPS,
               '-frames:v', str(n), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p', out)
        else:
            sh('ffmpeg', '-y', '-loglevel', 'error', '-f', 'lavfi', '-i', 'color=c=0xf3f8fb:s=1080x1920:r=%d' % FPS,
               '-frames:v', str(n), '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p', out)
        segs.append(out)
    lst = os.path.join(work, 'segs.txt')
    open(lst, 'w').write(''.join("file '%s'\n" % x for x in segs))
    bg = os.path.join(work, 'bg.mp4')
    sh('ffmpeg', '-y', '-loglevel', 'error', '-f', 'concat', '-safe', '0', '-i', lst, '-c', 'copy', bg)
    return bg


async def page_info(html):
    from playwright.async_api import async_playwright
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={'width': 1080, 'height': 1920})
        await pg.goto('file://' + html)
        await pg.wait_for_timeout(800)
        v = await pg.evaluate('window.VIDEO_SCENES')
        await b.close()
    return v


async def frames(html, dur, mp4, cover, bg):
    from playwright.async_api import async_playwright
    ff = subprocess.Popen(['ffmpeg', '-y', '-loglevel', 'error', '-i', bg, '-f', 'image2pipe', '-framerate', str(FPS), '-c:v', 'png', '-i', '-',
                           '-filter_complex', '[0:v][1:v]overlay=0:0:format=auto:shortest=1,format=yuv420p',
                           '-c:v', 'libx264', '-preset', 'veryfast', '-crf', '19', '-pix_fmt', 'yuv420p', mp4], stdin=subprocess.PIPE)
    async with async_playwright() as p:
        b = await p.chromium.launch()
        pg = await b.new_page(viewport={'width': 1080, 'height': 1920})
        await pg.goto('file://' + html)
        await pg.wait_for_timeout(1200)
        N = int(round(dur * FPS))
        for i in range(N):
            await pg.evaluate('render(%f)' % (i / FPS))
            buf = await pg.screenshot(type='png', omit_background=True)
            ff.stdin.write(buf)
        await b.close()
    ff.stdin.close(); ff.wait()
    if ff.returncode:
        raise SystemExit('ffmpeg فشل')
    sh('ffmpeg', '-y', '-loglevel', 'error', '-ss', '2.2', '-i', mp4, '-frames:v', '1', '-q:v', '3', cover)


def main():
    spec = json.loads(sys.argv[1]) if not os.path.exists(sys.argv[1]) else json.load(open(sys.argv[1]))
    out = os.path.abspath(sys.argv[2]); os.makedirs(out, exist_ok=True)
    work = os.path.join(out, 'work'); os.makedirs(work, exist_ok=True)
    fonts = os.environ.get('HDF_FONTS', os.path.join(ROOT, 'fonts'))
    # الصور
    imgs = []
    for i, u in enumerate(spec['images'][:6]):
        try:
            p = os.path.join(work, 'src%d' % i)
            dl(u, p)
            name, cut = prep_image(p, os.path.join(work, 'img%d.png' % i))
            imgs.append({'src': name, 'cut': cut})
        except Exception as e:
            print('image skipped', u, e)
    if not imgs:
        raise SystemExit('ما فيه صور صالحة للمنتج')
    cuts = [x for x in imgs if x['cut']]
    # صور الخلفية البيضاء (صور المنتج نفسه) أولاً، والصور التسويقية اللي فيها كتابة نتجنبها إذا فيه بدائل
    imgs = cuts if len(cuts) >= 2 else cuts + [x for x in imgs if not x['cut']]
    shutil.copy(os.path.join(ROOT, 'assets', 'logo.png'), os.path.join(work, 'logo.png'))
    # الصوت والتوقيت
    v = make_voice(spec, work)
    vdur = duration(v)
    T = timing(spec['lines'], vdur, silences(v))
    dur = T[-1][1]
    print('voice', round(vdur, 2), 'video', round(dur, 2), T)
    # الصفحة
    page = open(os.path.join(HERE, 'scene.html'), encoding='utf-8').read()
    page = page.replace('FONTDIR', 'file://' + fonts).replace('LOGO', 'logo.png')
    # لقطات الاستخدام الحقيقية (Pixabay): [الميزة 1، الميزة 3، الفائدة]
    got = []
    for i, u in enumerate((spec.get('broll') or [])[:5]):
        pth = None
        if u:
            try:
                pth = os.path.join(work, 'clip%d.mp4' % i); dl(u, pth)
                if os.path.getsize(pth) < 50000: pth = None
            except Exception as e:
                print('broll skipped', u, e); pth = None
        got.append(pth)
    view = dict(spec); view['images'] = imgs; view['broll'] = [bool(x) for x in got]
    inject = '<script>window.SPEC=%s;window.TIMING=%s;</script>' % (json.dumps(view, ensure_ascii=False), json.dumps(T))
    page = page.replace('<body>', '<body>' + inject, 1)
    html = os.path.join(work, 'index.html')
    open(html, 'w', encoding='utf-8').write(page)
    # لقطات الاستخدام الحقيقية (Pixabay) لمشاهد: الميزة 1 والميزة 3 والفائدة
    vmap = asyncio.run(page_info(html))          # لكل مشهد: رقم اللقطة أو -1
    clips = {k: got[c] for k, c in enumerate(vmap) if c is not None and c >= 0 and c < len(got) and got[c]}
    vid = [k in clips for k in range(len(vmap))]
    print('theme', spec.get('theme'), 'video scenes', clips)
    bg = build_background(T, vid, clips, work, dur)
    video = os.path.join(work, 'video.mp4')
    asyncio.run(frames(html, dur, video, os.path.join(out, 'cover.jpg'), bg))
    m = os.path.join(work, 'music.wav')
    music(m, dur, [a for a, b in T[1:]])
    sh('ffmpeg', '-y', '-loglevel', 'error', '-i', video, '-i', v, '-i', m, '-filter_complex',
       '[1:a]adelay=400|400,aresample=44100,acompressor=threshold=-18dB:ratio=3:attack=5:release=80,volume=1.5,apad,asplit=2[vo1][vo2];'
       '[2:a]volume=0.28[m];[m][vo1]sidechaincompress=threshold=0.05:ratio=5:attack=10:release=300[md];'
       '[md][vo2]amix=inputs=2:normalize=0:duration=first,alimiter=limit=0.95[a]',
       '-map', '0:v', '-map', '[a]', '-c:v', 'copy', '-c:a', 'aac', '-b:a', '192k', '-t', '%.2f' % dur, '-movflags', '+faststart',
       os.path.join(out, 'short.mp4'))
    json.dump({'rid': spec['rid'], 'productId': spec.get('productId'), 'name': spec['name'], 'duration': round(dur, 2)},
              open(os.path.join(out, 'info.json'), 'w'), ensure_ascii=False)
    shutil.rmtree(work, ignore_errors=True)
    print('done', dur)


if __name__ == '__main__':
    main()
