"""Unpack the results that the export cell of pareto_compare.ipynb printed into its output.

With VS Code + Colab there is no Drive and no files.download: the export cell prints the
results folder as a base64 zip between two marker lines. Save the notebook in VS Code
(the output is stored in the local .ipynb), then, on your own computer:

    python extract_results.py pareto_compare.ipynb colab_results

The last export in the notebook is used. Nothing needs a network or an account.
"""
import argparse
import base64
import io
import json
import zipfile
from pathlib import Path

BEGIN, END = '-----BEGIN QAOA RESULTS-----', '-----END QAOA RESULTS-----'


def last_export(notebook):
    """Base64 text of the last export block in the notebook's outputs (None if there is none)."""
    nb = json.loads(Path(notebook).read_text(encoding='utf-8'))
    found = None
    for cell in nb.get('cells', []):
        for out in cell.get('outputs', []):
            text = out.get('text') or out.get('data', {}).get('text/plain') or ''
            text = ''.join(text) if isinstance(text, list) else text
            if BEGIN in text and END in text:
                found = text.split(BEGIN, 1)[1].split(END, 1)[0]
    return None if found is None else ''.join(found.split())


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('notebook', type=Path, help='the saved .ipynb with the export output')
    ap.add_argument('out', type=Path, nargs='?', default=Path('colab_results'), help='target folder')
    args = ap.parse_args()
    data = last_export(args.notebook)
    if data is None:
        raise SystemExit(f'no export block in {args.notebook}: run the export cell and save the notebook')
    with zipfile.ZipFile(io.BytesIO(base64.b64decode(data))) as z:
        args.out.mkdir(parents=True, exist_ok=True)
        for name in z.namelist():
            if Path(name).name != name:                     # only plain file names
                raise SystemExit(f'unexpected path in the archive: {name}')
        z.extractall(args.out)
        print(f'{len(z.namelist())} files -> {args.out}/:', ', '.join(z.namelist()))


if __name__ == '__main__':
    main()
