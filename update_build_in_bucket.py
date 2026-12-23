from google.cloud import storage
from pathlib import Path
import os
import io
import tempfile
import zipfile
import argparse
import sys

def main(build_path: Path):
    # <prefix>_<YYYYMMDD>.<ext>  ->  archive folder. Each prefix is its own build: an
    # upload only replaces the previous build with exactly the same prefix, so the
    # portable zip, the installer and the GPU builds no longer overwrite each other.
    builds = {
        'SharkEye_macOS_Intel': 'macos_intel',
        'SharkEye_macOS_Silicon': 'macos_silicon',
        'SharkEye_Windows': 'windows',
        'SharkEye_Windows_Setup': 'windows_setup',
        'SharkEye_Windows_GPU': 'windows_gpu',
        'SharkEye_Windows_GPU_Setup': 'windows_gpu_setup',
        }

    # Exit non-zero on a bad name: CI writes latest_version.json only after this succeeds.
    build_prefix = '_'.join(build_path.stem.split('_')[:-1])
    if build_prefix not in builds:
        sys.exit(f'File must be named <one of {sorted(builds)}>_<date>: {build_path.name}')

    if not build_path.name.endswith(('.zip', '.dmg', '.exe')):
        sys.exit('File must be a .zip, .dmg or .exe')
    
    client = storage.Client()
    bucket = client.bucket('sharkeye-app-build')
    
    # Find existing build
    target_folder = builds[build_prefix]
    
    build_blobs = client.list_blobs('sharkeye-app-build')
    current_build = None
    for b in build_blobs:
        # Top-level blobs only (archive/ holds old builds).
        if '/' not in b.name and '_'.join(Path(b.name).stem.split('_')[:-1]) == build_prefix:
            current_build = b
    
    # Move build to archive
    if current_build:
        new_archive_path = f"archive/{target_folder}/{current_build.name}"
        bucket.copy_blob(
            current_build, bucket, new_archive_path
        )
        bucket.delete_blob(current_build.name)

    # Upload zip folder to bucket   
    blob_path = build_path.name
    blob = bucket.blob(blob_path)
    blob.upload_from_filename(build_path)
    if current_build:
        print(f"{target_folder} Build Uploaded Successfully. Previous {target_folder} build moved to {new_archive_path}")
    else:
        print(f"{target_folder} Build Uploaded Successfully.")

def parse_args(): 
    parser = argparse.ArgumentParser(description="Upload ")
    parser.add_argument('--build_path', type=str, required=False, help='Filepath to build ZIP file')
    return parser.parse_args()

if __name__ == '__main__':
    args = parse_args()
    if not args.build_path:
        zip_path = "SharkEye_Windows_Test.zip"
        text_filename = "blank.txt"

        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
            zf.writestr(text_filename, "")
        args.build_path = zip_path

    args.build_path = Path(args.build_path)
    main(args.build_path)