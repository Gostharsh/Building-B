from PIL import Image
import numpy as np
import os

input_dir = "masks"
output_dir = "converted_masks"
os.makedirs(output_dir, exist_ok=True)

for fname in sorted(os.listdir(input_dir)):
    path = os.path.join(input_dir, fname)
    mask = Image.open(path).convert("L")  # ensure grayscale
    mask_np = np.array(mask)
    
    # Convert 255 → 1, 0 stays 0
    mask_bin = (mask_np > 127).astype(np.uint8)

    # Save as new mask
    out_path = os.path.join(output_dir, fname)
    Image.fromarray(mask_bin).save(out_path)

print("✅ All masks converted and saved to 'converted_masks/'")
