"""Conta parâmetros dos modelos base lendo os pesos reais (sem torch).

XLM-RoBERTa: só o cabeçalho do .safetensors (8 bytes de tamanho + JSON).
BERTimbau e mDeBERTa: baixa o pytorch_model.bin (zip + pickle) e lê as formas.
Uso: python scripts/src/contar_parametros.py -> docs/parametros.txt
"""
import json, struct, urllib.request, re, zipfile, pickle, io, pathlib, collections

MODELOS = {
    'BERTimbau-base': ('neuralmind/bert-base-portuguese-cased', 'pytorch_model.bin'),
    'XLM-RoBERTa-base': ('FacebookAI/xlm-roberta-base', 'model.safetensors'),
    'mDeBERTa-v3-base': ('microsoft/mdeberta-v3-base', 'pytorch_model.bin'),
}
CACHE = pathlib.Path('modelos'); CACHE.mkdir(exist_ok=True)

def http(url, rng=None):
    h = {'Range': rng} if rng else {}
    return urllib.request.urlopen(urllib.request.Request(url, headers=h), timeout=120)

def formas_safetensors(url):
    n = struct.unpack('<Q', http(url, 'bytes=0-7').read(8))[0]
    assert n < 50_000_000, n
    cab = json.loads(http(url, f'bytes=8-{8 + n - 1}').read(n))
    return {k: tuple(v['shape']) for k, v in cab.items() if k != '__metadata__'}

class _Tensor:
    def __init__(self, shape): self.shape = shape
class _Storage:
    def __init__(self, storage, offset, size, stride, *rest): self.shape = tuple(size)
class _Stub(pickle.Unpickler):
    def find_class(self, mod, name):
        if name == '_rebuild_tensor_v2':
            return _Storage
        if mod in ('collections', 'builtins') and name in ('OrderedDict', 'set'):
            return {'OrderedDict': collections.OrderedDict, 'set': set}[name]
        return type(name, (), {'__reduce__': lambda self: (str, (name,))})
    def persistent_load(self, pid):
        return pid

def formas_bin(url):
    dest = CACHE / (url.split('/_resolve/')[0].split('https://huggingface.co/')[1].replace('/', '_') + '.bin')
    if not dest.exists() or dest.stat().st_size == 0:
        with http(url) as r, open(dest, 'wb') as f:
            while True:
                b = r.read(1 << 22)
                if not b: break
                f.write(b)
    with open(dest, 'rb') as fh:
        magic = fh.read(4)
    if magic[:2] == b'PK':
        with zipfile.ZipFile(dest) as z:
            pk = [n for n in z.namelist() if n.endswith('data.pkl')][0]
            dados = z.read(pk)
    else:  # formato legado do torch: pickle seguido dos tensores crus
        with open(dest, 'rb') as fh:
            obj = None
            while True:  # formato legado: mágica, versão, sys_info, pesos e bytes crus
                try:
                    o = _Stub(fh).load()
                except Exception:
                    break
                if isinstance(o, dict) and any(isinstance(v, _Storage) for v in o.values()):
                    obj = o
                    break
        return {k: tuple(v.shape) for k, v in obj.items() if isinstance(v, _Storage)}
    obj = _Stub(io.BytesIO(dados)).load()
    return {k: tuple(v.shape) for k, v in obj.items() if isinstance(v, _Storage)}

def prod(f):
    p = 1
    for d in f: p *= d
    return p

def ffn(k):
    m = re.search(r'encoder\.layer\.(\d+)\.(intermediate|output)\.dense\.', k)
    return int(m.group(1)) if m else None

LINHAS = []
def log(*a):
    s = ' '.join(str(x) for x in a); LINHAS.append(s); print(s)

for nome, (repo, arq) in MODELOS.items():
    url = f'https://huggingface.co/{repo}/resolve/main/{arq}'
    f = formas_safetensors(url) if arq.endswith('.safetensors') else formas_bin(url)
    def modelo(k):  # só o encoder + embeddings + pooler; fora: cabeças de MLM e cópias _weight
        return not k.startswith(('cls.', 'lm_head', 'lm_predictions', 'mask_predictions')) and not k.endswith('._weight')
    total = sum(prod(v) for k, v in f.items() if modelo(k))
    encoder = {k: v for k, v in f.items() if '.encoder.layer.' in k and modelo(k)}
    emb = total - sum(prod(v) for v in encoder.values())
    por_camada = {}
    for k, v in f.items():
        if ffn(k) is not None and modelo(k):
            por_camada[ffn(k)] = por_camada.get(ffn(k), 0) + prod(v)
    ffn_camada = sorted(set(por_camada.values()))
    assert len(ffn_camada) == 1, ffn_camada
    ffn_camada = ffn_camada[0]
    extra4 = 2 * ffn_camada * 4
    log(f'== {nome} ({repo}, {arq})')
    log(f'  parâmetros no arquivo: {total:,}')
    log(f'  embeddings + fora do encoder: {emb:,} | encoder (12 camadas): {total - emb:,} | por camada: {(total - emb)//12:,}')
    log(f'  FFN por camada (intermediate + output): {ffn_camada:,} | nas 12 camadas: {ffn_camada*12:,}')
    log(f'  híbrido k=4 (2 cópias extras em 4 camadas): +{extra4:,} = {total + extra4:,} ({extra4/total*100:.2f}%)')
    log(f'  híbrido k=12: +{2*ffn_camada*12:,} = {total + 2*ffn_camada*12:,}')
    log('  fora do modelo usado:', sorted(k for k in f if not modelo(k)))
    log()

open('docs/parametros.txt', 'w').write('\n'.join(LINHAS) + '\n')
