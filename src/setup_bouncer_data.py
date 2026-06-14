import os
import shutil
import urllib.request
import time
from tqdm import tqdm

# --- CONFIGURATION ---
# Change this path to point to your main Kaggle Retina training images folder
EXISTING_RETINA_DIR = r"data/train_images" 

TARGET_BASE_DIR = r"data/bouncer_training"
JUNK_DIR = os.path.join(TARGET_BASE_DIR, "junk_images")
VALID_DIR = os.path.join(TARGET_BASE_DIR, "valid_retinas")

NUM_IMAGES_PER_CLASS = 1000

def setup_directories():
    print("📁 Creating Bouncer training directories...")
    os.makedirs(JUNK_DIR, exist_ok=True)
    os.makedirs(VALID_DIR, exist_ok=True)

def copy_existing_retinas():
    print(f"👁️ Copying {NUM_IMAGES_PER_CLASS} retinal images from your dataset...")
    if not os.path.exists(EXISTING_RETINA_DIR):
        print(f"❌ Error: Cannot find your source retina folder at: {EXISTING_RETINA_DIR}")
        print("Please update the 'EXISTING_RETINA_DIR' path at the top of the script.")
        return False
        
    all_images = [f for f in os.listdir(EXISTING_RETINA_DIR) if f.lower().endswith(('.png', '.jpg', '.jpeg'))]
    
    if len(all_images) < NUM_IMAGES_PER_CLASS:
        print(f"⚠️ Warning: Found only {len(all_images)} images. Copying all available.")
        to_copy = all_images
    else:
        to_copy = all_images[:NUM_IMAGES_PER_CLASS]
        
    copied = 0
    for img_name in tqdm(to_copy, desc="Copying Eyes"):
        src_path = os.path.join(EXISTING_RETINA_DIR, img_name)
        dst_path = os.path.join(VALID_DIR, img_name)
        shutil.copy(src_path, dst_path)
        copied += 1
        
    print(f"✅ Successfully copied {copied} retinal images.")
    return True

def download_junk_images():
    print(f"🌐 Downloading {NUM_IMAGES_PER_CLASS} out-of-distribution junk images...")
    
    # We use Lorem Picsum to fetch highly varied, unique high-resolution photos
    base_url = "https://picsum.photos/224/224"
    
    headers = {'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64)'}
    downloaded = 0
    
    # Track existing files to avoid overwriting if run twice
    existing_count = len(os.listdir(JUNK_DIR))
    if existing_count >= NUM_IMAGES_PER_CLASS:
        print("✅ Junk images folder already populated.")
        return

    progress_bar = tqdm(total=NUM_IMAGES_PER_CLASS, desc="Downloading Junk")
    
    while downloaded < NUM_IMAGES_PER_CLASS:
        file_name = f"junk_{downloaded + existing_count:04d}.jpg"
        file_path = os.path.join(JUNK_DIR, file_name)
        
        try:
            req = urllib.request.Request(base_url, headers=headers)
            with urllib.request.urlopen(req, timeout=5) as response, open(file_path, 'wb') as out_file:
                out_file.write(response.read())
            downloaded += 1
            progress_bar.update(1)
            # Short sleep to respect public endpoint rate limiting
            time.sleep(0.05)
        except Exception:
            # Skip transient network drops/timeouts silently and retry
            continue
            
    progress_bar.close()
    print(f"✅ Successfully downloaded {downloaded} random non-retinal images.")

if __name__ == "__main__":
    start_time = time.time()
    setup_directories()
    
    # Run pipeline steps
    retina_success = copy_existing_retinas()
    if retina_success:
        download_junk_images()
        elapsed = (time.time() - start_time) / 60
        print(f"\n🚀 Pipeline complete! Execution time: {elapsed:.2f} minutes.")
        print(f"Location: {os.path.abspath(TARGET_BASE_DIR)}")