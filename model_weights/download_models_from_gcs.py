from google.cloud import storage
from pathlib import Path
from tqdm import tqdm
import requests
import os
import sys

def download_models_from_gcs():
    """
    Download models from GCS bucket. If direct access fails, fall back to API.
    """
    
    target_folder = "model_weights"
    Path(target_folder).mkdir(parents=True, exist_ok=True)
    
    # Try direct GCS access first
    try:
        client = storage.Client()
        model_blobs = client.list_blobs('sharkeye-app-models')
        models = tqdm(list(model_blobs), desc="Downloading models")
        for b in models:
            models.set_description(f"Downloading {b.name}")
            file_path = f"{target_folder}/{b.name}"
            Path(file_path).parent.mkdir(parents=True, exist_ok=True)
            b.download_to_filename(file_path)
        print("Successfully downloaded models using direct GCS access")
        return
    except Exception as e:
        print(f"Direct GCS access failed: {e}")
        print("Falling back to API...")
       
    # Signed-URL API: the same code path the app uses to fetch missing weights on
    # first run (src/weights_manager.py): .part file, size + MD5 check, then rename.
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src"))
    import weights_manager

    try:
        urls = weights_manager.fetch_signed_urls()
        bar = tqdm(total=0, unit="B", unit_scale=True, desc="Downloading models")

        def progress(done, total, name):
            bar.set_description(f"Downloading {name}")
            bar.total = total or None
            bar.n = done
            bar.refresh()

        weights_manager.download_weights(list(urls), dest_dir=target_folder,
                                         progress=progress, make_fp16=False)
        bar.close()
        print("Successfully downloaded models using API signed URLs")
    except Exception as e:
        raise Exception(f"Failed to download models from API: {e}")

def make_fp16_sam():
    """The app bundles an fp16 copy of SAM (half the size); derive it locally."""
    try:
        from make_fp16_sam import make_fp16
    except ImportError:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from make_fp16_sam import make_fp16
    src = os.path.join("model_weights", "sam_vit_b_01ec64.pth")
    if os.path.exists(src):
        make_fp16(src, os.path.join("model_weights", "sam_vit_b_01ec64_fp16.pth"))


if __name__ == "__main__":
    download_models_from_gcs()
    make_fp16_sam() 