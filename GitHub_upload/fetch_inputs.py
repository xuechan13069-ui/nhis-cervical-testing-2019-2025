"""Fetch only the 8 official NHIS CSV archives and verify their recorded hashes."""
from pathlib import Path
import hashlib
import json
import zipfile
import requests

root=Path(__file__).resolve().parent
items=json.loads((root/'inputs_manifest.json').read_text(encoding='utf-8'))
for item in items:
    folder=root/'work'/'raw'/str(item['year']);folder.mkdir(parents=True,exist_ok=True)
    archive=folder/item['file']; partial=archive.with_suffix('.part')
    if not archive.is_file():
        with requests.get(item['url'],stream=True,timeout=(30,180)) as r:
            r.raise_for_status()
            with partial.open('wb') as f:
                for chunk in r.iter_content(1024*1024): f.write(chunk)
        partial.replace(archive)
    with archive.open('rb') as f: actual=hashlib.file_digest(f,'sha256').hexdigest()
    if actual!=item['sha256']:
        raise RuntimeError(f"SHA-256 mismatch for {archive.name}; the official file may have been updated. Review the NCHS release before using a different file.")
    csv_name=archive.name.replace('csv.zip','.csv')
    with zipfile.ZipFile(archive) as z:
        matches=[n for n in z.namelist() if Path(n).name.lower()==csv_name.lower()]
        if len(matches)!=1: raise RuntimeError(f'Expected the CSV {csv_name} in {archive.name}')
        with z.open(matches[0]) as source,(folder/csv_name).open('wb') as dest:
            for block in iter(lambda:source.read(1024*1024),b''): dest.write(block)
    print('Verified',item['year'],archive.name,flush=True)
