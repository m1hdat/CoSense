"""Fetch the exact public artifacts recorded in SOURCES.json; no weights.

Optional retrieval dependency: kagglesdk==0.1.40 (outside project requirements).
Changing latest output or dataset bytes fails the recorded digest check.
"""
import argparse
from functools import partial
import hashlib
import json
from pathlib import Path


def checked_bytes(response, expected):
    response.raise_for_status()
    content = bytearray()
    for chunk in response.iter_content(1_048_576):
        content.extend(chunk)
        if len(content) > expected['bytes']:
            raise ValueError('Download exceeds recorded artifact size')
    if (len(content) != expected['bytes'] or
            hashlib.sha256(content).hexdigest() != expected['sha256']):
        raise ValueError('Artifact changed; retrieve the recorded version instead')
    return bytes(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    try:
        from kagglesdk.kaggle_client import KaggleClient
        from kagglesdk.kernels.types.kernels_api_service import ApiListKernelSessionOutputRequest
        from kagglesdk.datasets.types.dataset_api_service import ApiDownloadDatasetRequest
        import requests
    except ImportError as error:
        parser.exit(2, f'Optional retrieval dependency missing: {error}. Install kagglesdk==0.1.40.\n')
    sources = json.loads(Path(__file__).with_name('SOURCES.json').read_text())['sources']
    root = args.output.resolve(); root.mkdir(parents=True, exist_ok=True)
    for source in sources:
        pending = []
        for record in source['files']:
            path = (root/record['path']).resolve()
            if not path.is_relative_to(root):
                raise ValueError('Artifact destination escapes output folder')
            if path.exists():
                if hashlib.sha256(path.read_bytes()).hexdigest() != record['sha256']:
                    raise ValueError('Existing artifact differs; refusing overwrite')
            else:
                pending.append((record, path))
        if not pending:
            continue
        with KaggleClient() as client:
            session = client.http_client()._session
            session.send = partial(session.send, timeout=(10, 30))
            if source['kind'] == 'dataset':
                request = ApiDownloadDatasetRequest()
                request.owner_slug = source['owner']; request.dataset_slug = source['slug']
                with client.datasets.dataset_api_client.download_dataset(request) as response:
                    content = checked_bytes(response, pending[0][0])
                record, path = pending[0]
                path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
            else:
                request = ApiListKernelSessionOutputRequest()
                request.user_name = source['owner']; request.kernel_slug = source['slug']
                request.page_size = 100
                if source['version_number'] is not None:
                    request.version_label = f"v{source['version_number']}"
                output = client.kernels.kernels_api_client.list_kernel_session_output(request)
                urls = {file.file_name: file.url for file in output.files}
                for record, path in pending:
                    with requests.get(urls[Path(record['path']).name], stream=True, timeout=(10, 30)) as response:
                        content = checked_bytes(response, record)
                    path.parent.mkdir(parents=True, exist_ok=True); path.write_bytes(content)
        print('Verified:', source['owner']+'/'+source['slug'], flush=True)


if __name__ == '__main__':
    main()
