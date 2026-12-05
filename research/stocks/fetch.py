from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlretrieve
import time, argparse, json
base='https://huggingface.co/datasets/tejhq/indian-markets/resolve/0b0f14a89c22cf23195c6a714f6df34ea2264264/'
parser=argparse.ArgumentParser(description='Download the pinned market and sector snapshots and import exported Kaggle source cells')
parser.add_argument('workspace',type=Path)
parser.add_argument('--v9',type=Path)
parser.add_argument('--v10',type=Path)
args=parser.parse_args()
root=args.workspace/'snapshot'
root.mkdir(parents=True,exist_ok=True)
for name,path in [('v9',args.v9),('v10',args.v10)]:
    if path:
        cells=[c for c in json.loads(path.read_text(encoding='utf8'))['cells'] if c['cell_type']=='code']
        for i,c in enumerate(cells):
            source=''.join(c['source']).replace('\r\n','\n').rstrip('\n')+'\n'
            (args.workspace/f'{name}-{i}.py').write_bytes(source.replace('\n','\r\n').encode())
sector=root/'sectors.parquet'
if not sector.exists():
    urlretrieve('https://raw.githubusercontent.com/prathmeshgupta/nifty-pit-universe/2cb41455d07418748f9bfce2039ca6d241fab011/output/pit_nifty_500.parquet',sector.with_suffix('.part'))
    sector.with_suffix('.part').replace(sector)
def get(path):
    p=root/path
    p.parent.mkdir(parents=True,exist_ok=True)
    if p.exists():return
    for retry in range(4):
        try:
            urlretrieve(base+path,p.with_suffix('.part'))
            p.with_suffix('.part').replace(p)
            print(path,flush=True)
            return
        except Exception:
            if retry==3:raise
            time.sleep(2**retry)
with ThreadPoolExecutor(5) as pool:
    list(pool.map(get,['universe/nse_liquid.parquet','symbol_history/nse.parquet']+[f'prices_adjusted/nse_{y}.parquet' for y in range(2012,2027)]+[f'delivery/nse/year={y}/nse_{y}.parquet' for y in range(2012,2027)]))

