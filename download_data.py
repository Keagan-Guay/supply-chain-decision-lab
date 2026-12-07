"""Recover official Lokad sample files from documented Internet Archive captures."""
from pathlib import Path
from urllib.request import urlretrieve
import hashlib, json

CAPTURES = {
    'Items': ('20190822110520', 'http'),
    'Orders': ('20230521071328', 'https'),
    'PurchaseOrders': ('20190822113216', 'http'),
    'Suppliers': ('20190822115351', 'http'),
    'BOM': ('20190822123633', 'http'),
}

def manifest(folder):
    records = []
    for name, (stamp, protocol) in CAPTURES.items():
        filename = f'Lokad_{name}.tsv'
        source = f'{protocol}://docs.lokad.com/sample-files/{filename}'
        records.append({'file': filename, 'original_source': source,
            'archive_source': f'https://web.archive.org/web/{stamp}id_/{source}',
            'capture_timestamp': stamp,
            'sha256': hashlib.sha256((folder/filename).read_bytes()).hexdigest()})
    return records

if __name__ == '__main__':
    folder = Path(__file__).parent/'data'
    folder.mkdir(exist_ok=True)
    for name, (stamp, protocol) in CAPTURES.items():
        filename = f'Lokad_{name}.tsv'
        url = f'https://web.archive.org/web/{stamp}id_/{protocol}://docs.lokad.com/sample-files/{filename}'
        print(f'Downloading {filename}', flush=True)
        urlretrieve(url, folder/filename)
    (folder/'manifest.json').write_text(json.dumps(manifest(folder), indent=2))
