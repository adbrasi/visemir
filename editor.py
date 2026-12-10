"""Editor de pós-produção do visemir: servidor local + página (editor/). Abre um set do generate sobre um vídeo,
deixa ajustar posição (keyframes do tracking + deslocamento de cada boca), pintar a máscara, gerar outra versão de
uma boca e exportar (Phaser, Godot, JSON com tracking, vídeo).

As bocas (versões, máscaras, deslocamentos) são do personagem e valem para qualquer animação dele; keyframes do
tracking e o giro são de cada vídeo. Estado em <set>/edit.json; gerações e máscaras editadas em <set>/edit/;
exportações em <set>/exports/<vídeo>_<data>/. Nada do que o generate gravou é sobrescrito."""
import io, json, threading, time, webbrowser
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler
from pathlib import Path
from urllib.parse import urlparse

import cv2
import numpy as np
from PIL import Image

import cli
import visemir_core as core

STATIC = Path(__file__).resolve().parent / 'editor'
TYPES = {'.html': 'text/html; charset=utf-8', '.js': 'text/javascript; charset=utf-8', '.css': 'text/css; charset=utf-8'}
log = core.log


def png_bytes(arr):
    b = io.BytesIO(); Image.fromarray(arr).save(b, 'PNG'); return b.getvalue()


def png_array(raw, mode):
    return np.asarray(Image.open(io.BytesIO(raw)).convert(mode))


def T(dx, dy):
    return np.array([[1, 0, dx], [0, 1, dy], [0, 0, 1]], np.float64)


def interp_keys(keys, n):
    """Correção do tracking por frame: interpolação linear entre keyframes, constante fora deles."""
    out = np.zeros((n, 2))
    ks = sorted(keys, key=lambda k: k['f'])
    if not ks:
        return out
    f = np.array([k['f'] for k in ks], np.float64); f_all = np.arange(n)
    out[:, 0] = np.interp(f_all, f, [k['dx'] for k in ks])
    out[:, 1] = np.interp(f_all, f, [k['dy'] for k in ks])
    return out


class Project:
    def __init__(self, set_dir, video):
        self.sd = Path(set_dir)
        meta_p = self.sd / 'meta.json'
        if not meta_p.is_file() or not (self.sd / 'grid_out.png').is_file():
            raise core.VisemirError(f'{self.sd} não é um set completo. Rode antes: cli.py generate ENTRADA -o {self.sd}')
        self.meta = json.loads(meta_p.read_text()); self.det = self.meta['detection']
        self.ref = cli.load(self.sd / 'ref.png')
        self.ed = self.sd / 'edit'; self.ed.mkdir(exist_ok=True)
        self.state_p = self.sd / 'edit.json'
        video = Path(video or self.meta['source']).resolve()
        old = json.loads(self.state_p.read_text()) if self.state_p.is_file() else {}
        if 'keys' in old:  # edit.json de antes dos vídeos separados: os keyframes eram do vídeo que estava aberto
            old.setdefault('videos', {})[old.get('video', str(video))] = {'keys': old.pop('keys')}
        self.state = {'sequence': core.DEFAULT_SEQ, 'hold': 4, 'style': 'anime', 'offsets': {n: [0, 0] for n in core.NAMES},
                      'active': {n: 0 for n in core.NAMES}, 'videos': {}, **{k: v for k, v in old.items() if k != 'video'}}
        self.vid = str(video)
        self.video_state = {'keys': [], 'rotate': True, **self.state['videos'].get(self.vid, {})}
        self.state['videos'][self.vid] = self.video_state
        self.lock = threading.Lock()
        self._seed_candidates()
        self.src = cli.Source(video)
        if not self.src.is_video:
            raise core.VisemirError(f'{video} não é um vídeo')
        log(f'lendo {self.src.n} frames de {video.name}...')
        self.frames = [self.src.get(i) for i in range(self.src.n)]
        self.jpgs = [cv2.imencode('.jpg', cv2.cvtColor(f, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes()
                     for f in self.frames]
        self.Hs, self.ccs, self.ref_index = self._track(video)
        self.save_state()

    # ------------------------------------------------------------ gerações e máscaras (recorte SxS)
    def cdir(self, name):
        return self.ed / 'candidates' / name

    def _seed_candidates(self):
        """Geração 0 de cada boca = o quadro do grid do generate."""
        if all((self.cdir(n) / '0.png').is_file() for n in core.NAMES):
            return
        for n, t in zip(core.NAMES, core.grid_tiles(cli.load(self.sd / 'grid_out.png'), self.det)):
            self.cdir(n).mkdir(parents=True, exist_ok=True); cli.save(self.cdir(n) / '0.png', t)

    def count(self, name):
        return len(list(self.cdir(name).glob('[0-9]*.png')))

    def tile(self, name, k):
        return cli.load(self.cdir(name) / f'{k}.png')

    def mask_path(self, name, k):
        return self.ed / 'masks' / name / f'{k}.png'

    def mask(self, name, k):
        """Máscara 0..255 (uint8 SxS): a editada, ou a automática na primeira vez."""
        p = self.mask_path(name, k)
        if not p.is_file():
            a = core.tile_mask(self.ref, self.det, self.tile(name, k))
            p.parent.mkdir(parents=True, exist_ok=True); Image.fromarray((a * 255).round().astype(np.uint8)).save(p)
        return np.asarray(Image.open(p).convert('L'))

    def set_mask(self, name, k, m):
        S = self.det['crop'][2]
        if m.shape != (S, S):
            raise core.VisemirError(f'máscara {m.shape} diferente do recorte {S}x{S}')
        p = self.mask_path(name, k); p.parent.mkdir(parents=True, exist_ok=True); Image.fromarray(m).save(p)

    def mask_op(self, name, k, op):
        m = self.mask(name, k)
        disk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        if op == 'grow':
            m = cv2.dilate(m, disk)
        elif op == 'shrink':
            m = cv2.erode(m, disk)
        elif op == 'soften':
            m = cv2.GaussianBlur(m, (0, 0), 0.8)
        elif op == 'auto':
            m = (core.tile_mask(self.ref, self.det, self.tile(name, k)) * 255).round().astype(np.uint8)
        else:
            raise core.VisemirError(f'operação de máscara desconhecida: {op}')
        self.set_mask(name, k, m)

    def regenerate(self, name, extra=''):
        """Outra versão de uma boca: o recorte da referência num quadro 1024, máscara na boca, GPT Image."""
        desc = dict(core.VISEMES)[name]
        S = self.det['crop'][2]; side = 1024
        tile_in = cv2.resize(core.crop_of(self.ref, self.det), (side, side), interpolation=cv2.INTER_LANCZOS4)
        a = np.full((side, side), 255, np.uint8); a[core._ellipse(side, *core.edit_ellipse(self.det, side))] = 0
        mask = np.dstack([np.zeros((side, side, 3), np.uint8), a])
        out = core.atlas_edit(tile_in, core.build_tile_prompt(desc, self.state['style'], extra.strip()), mask)
        t = cv2.resize(out, (S, S), interpolation=cv2.INTER_AREA)
        with self.lock:
            k = self.count(name); cli.save(self.cdir(name) / f'{k}.png', t)
            self.state['active'][name] = k; self.save_state()
        return k

    # ------------------------------------------------------------ tracking e estado
    def visemes(self, with_offsets=True):
        out = []
        for n in core.NAMES:
            k = self.state['active'][n]
            off = self.state['offsets'][n] if with_offsets else (0, 0)
            out.append(core.viseme_from_parts(self.ref, self.det, self.tile(n, k), self.mask(n, k) / 255.0, off))
        return out

    def _track(self, video):
        cache = self.ed / f'track_{video.stem}.json'
        if cache.is_file():
            d = json.loads(cache.read_text())
            if d.get('video') == str(video) and d.get('tracker') == core.TRACKER_VERSION and len(d['H']) == self.src.n:
                return [np.array(h) for h in d['H']], d['cc'], d['ref_frame']
        same = Path(self.meta.get('source', '')).resolve() == video
        ref_index = min(self.meta.get('ref_frame', 0) if same else 0, self.src.n - 1)
        log(f'rastreando {self.src.n} frames (uma vez; fica em {cache.name})...')
        Hs, ccs = core.track_all(lambda i: self.frames[i], self.src.n, self.ref, ref_index,
                                 core.make_tracker(self.ref, self.visemes(False), self.det))
        cache.write_text(json.dumps({'video': str(video), 'tracker': core.TRACKER_VERSION, 'ref_frame': ref_index,
                                     'H': [h.tolist() for h in Hs], 'cc': ccs}))
        return Hs, ccs, ref_index

    def save_state(self):
        """Grava; os keyframes de outros vídeos vêm do arquivo, que outro editor (outra animação) pode ter mudado."""
        if self.state_p.is_file():
            others = json.loads(self.state_p.read_text()).get('videos', {})
            self.state['videos'] = {**others, self.vid: self.video_state}
        self.state_p.write_text(json.dumps(self.state, indent=1))

    def update_state(self, body):
        with self.lock:
            for k in ('offsets', 'active', 'sequence', 'hold'):
                if k in body:
                    self.state[k] = body[k]
            for k in ('keys', 'rotate'):
                if k in body:
                    self.video_state[k] = body[k]
            core.parse_seq(self.state['sequence'])
            self.save_state()
        return {'H': self.H_list()}

    def paste_Hs(self):
        """Transformações da colagem neste vídeo: as do tracking, sem o giro se ele foi desligado."""
        if self.video_state['rotate']:
            return self.Hs
        c = core.mouth_center(self.det['mouth'])
        return [core.paste_transform(H, c, rotate=False) for H in self.Hs]

    def H_list(self):
        return [h[:2].ravel().tolist() for h in self.paste_Hs()]

    def info(self):
        h, w = self.frames[0].shape[:2]
        state = {k: v for k, v in self.state.items() if k != 'videos'}
        return {'n': self.src.n, 'fps': self.src.fps, 'size': [w, h], 'det': self.det, 'names': core.NAMES,
                'rest': core.REST, 'descriptions': dict(core.VISEMES), 'cc_low': core.CC_LOW,
                'ref_frame': self.ref_index, 'H': self.H_list(), 'cc': self.ccs,
                'counts': {n: self.count(n) for n in core.NAMES}, 'state': {**state, **self.video_state},
                'model': core.EDIT_MODEL, 'set': str(self.sd.resolve()), 'video': Path(self.vid).name}

    # ------------------------------------------------------------ exportação
    def corrected(self):
        g = interp_keys(self.video_state['keys'], self.src.n)
        return [H @ T(*g[k]) for k, H in enumerate(self.paste_Hs())]

    def export(self, video=True):
        out = self.sd / 'exports' / f'{Path(self.vid).stem}_{time.strftime("%Y%m%d_%H%M%S")}'
        vis = self.visemes()
        files, _ = core.export_files(self.ref, vis, self.det)
        Hs = self.corrected(); h, w = self.frames[0].shape[:2]
        files['visemes_atlas.json'] = core.embed_track(files['visemes_atlas.json'], self.src.fps, (w, h), Hs, self.ccs)
        core.write_files(files, out)
        written = sorted(files)
        if video:
            by = dict(zip(core.NAMES, vis)); seq = core.parse_seq(self.state['sequence'])
            write, close = cli.open_writer(out / 'video.mp4', w, h, self.src.fps, self.src.path)
            for k, fr in enumerate(self.frames):
                name = core.viseme_at(seq, int(self.state['hold']), k)
                write(fr if name == core.REST else core.composite(fr, by[name], Hs[k]))
            close(); written.append('video.mp4')
        log(f'exportado em {out}')
        return {'dir': str(out.resolve()), 'files': written}


def make_handler(proj):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def send(self, code, body, ctype='application/json; charset=utf-8'):
            if isinstance(body, (dict, list)):
                body = json.dumps(body).encode()
            self.send_response(code); self.send_header('Content-Type', ctype)
            self.send_header('Content-Length', str(len(body))); self.send_header('Cache-Control', 'no-store')
            self.end_headers(); self.wfile.write(body)

        def body(self):
            return self.rfile.read(int(self.headers.get('Content-Length') or 0))

        def route(self, method):
            parts = [p for p in urlparse(self.path).path.split('/') if p]
            try:
                if method == 'GET' and not parts:
                    return self.send(200, (STATIC / 'index.html').read_bytes(), TYPES['.html'])
                if method == 'GET' and len(parts) == 1 and (STATIC / parts[0]).suffix in TYPES and (STATIC / parts[0]).is_file():
                    return self.send(200, (STATIC / parts[0]).read_bytes(), TYPES[(STATIC / parts[0]).suffix])
                if method == 'GET' and parts == ['api', 'info']:
                    return self.send(200, proj.info())
                if method == 'POST' and parts == ['api', 'state']:
                    return self.send(200, proj.update_state(json.loads(self.body())))
                if method == 'GET' and parts == ['ref']:
                    return self.send(200, png_bytes(proj.ref), 'image/png')
                if method == 'GET' and parts[0] == 'frame':
                    return self.send(200, proj.jpgs[int(parts[1])], 'image/jpeg')
                if parts[0] in ('tile', 'mask') and len(parts) >= 3:
                    name, k = parts[1], int(parts[2])
                    if name not in core.NAMES or not 0 <= k < proj.count(name):
                        return self.send(404, {'error': 'boca ou geração inexistente'})
                    if method == 'GET' and parts[0] == 'tile':
                        return self.send(200, png_bytes(proj.tile(name, k)), 'image/png')
                    if method == 'GET' and parts[0] == 'mask':
                        return self.send(200, png_bytes(proj.mask(name, k)), 'image/png')
                    if method == 'PUT' and parts[0] == 'mask':
                        proj.set_mask(name, k, png_array(self.body(), 'L')); return self.send(200, {'ok': True})
                    if method == 'POST' and parts[0] == 'mask' and len(parts) == 4:
                        proj.mask_op(name, k, parts[3]); return self.send(200, {'ok': True})
                if method == 'POST' and parts[:2] == ['api', 'regen'] and len(parts) == 3:
                    if parts[2] not in core.NAMES:
                        return self.send(404, {'error': 'boca inexistente'})
                    k = proj.regenerate(parts[2], json.loads(self.body() or b'{}').get('extra', ''))
                    return self.send(200, {'k': k, 'count': proj.count(parts[2])})
                if method == 'POST' and parts == ['api', 'export']:
                    return self.send(200, proj.export(bool(json.loads(self.body() or b'{}').get('video', True))))
                return self.send(404, {'error': f'{method} {self.path} não existe'})
            except core.VisemirError as e:
                return self.send(400, {'error': str(e)})
            except Exception as e:  # o editor mostra o erro em vez de travar a página
                log(f'erro em {method} {self.path}: {e!r}')
                return self.send(500, {'error': f'{type(e).__name__}: {e}'})

        def do_GET(self): self.route('GET')
        def do_POST(self): self.route('POST')
        def do_PUT(self): self.route('PUT')
    return H


def serve(set_dir, video=None, port=8765, open_browser=True):
    proj = Project(set_dir, video)
    srv = ThreadingHTTPServer(('127.0.0.1', port), make_handler(proj))
    url = f'http://127.0.0.1:{srv.server_address[1]}/'
    log(f'editor em {url}  (Ctrl+C para sair)')
    if open_browser:
        threading.Timer(0.5, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        log('editor fechado.')
    finally:
        srv.server_close()
