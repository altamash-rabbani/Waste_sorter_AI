# Simple test script to verify setup
import os
import sys

print("=" * 60)
print("WASTE SORTING ROBOT - SETUP VERIFICATION")
print("=" * 60)

# Check Python version
print(f"\n✓ Python Version: {sys.version}")

# Check if dataset exists
dataset_path = "waste_dataset/train"

print(f"\n🔍 Checking for dataset folder: {dataset_path}")

if os.path.exists(dataset_path):
    print("✓ Dataset folder found!")
    
    # Check categories
    categories = ['cardboard', 'glass', 'metal', 'paper', 'plastic', 'trash']
    
    print("\n📊 Checking categories:")
    total_images = 0
    
    for category in categories:
        category_path = os.path.join(dataset_path, category)
        if os.path.exists(category_path):
            image_files = [f for f in os.listdir(category_path) 
                          if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            count = len(image_files)
            total_images += count
            
            status = "✓" if count >= 100 else "⚠"
            print(f"  {status} {category:12} : {count:4} images")
        else:
            print(f"  ❌ {category:12} : MISSING FOLDER!")
    
    print(f"\n📈 Total Images: {total_images}")
    
    if total_images > 0:
        print("\n✅ Dataset is ready!")
        print("\nNext step: Run the training script")
        print("Command: python train_model.py")
    else:
        print("\n❌ No images found! Please add images to category folders.")
        
else:
    print("❌ Dataset folder not found!")
    print("\nPlease create this structure:")
    print("  waste_dataset/")
    print("    └── train/")
    print("        ├── cardboard/")
    print("        ├── glass/")
    print("        ├── metal/")
    print("        ├── paper/")
    print("        ├── plastic/")
    print("        └── trash/")

# Check required libraries
print("\n" + "=" * 60)
print("CHECKING REQUIRED LIBRARIES")
print("=" * 60)

required_libraries = [
    'tensorflow',
    'keras', 
    'numpy',
    'matplotlib',
    'PIL',
    'cv2'
]

for lib in required_libraries:
    try:
        if lib == 'PIL':
            __import__('PIL')
        elif lib == 'cv2':
            __import__('cv2')
        else:
            __import__(lib)
        print(f"✓ {lib:15} : Installed")
    except ImportError:
        print(f"❌ {lib:15} : NOT INSTALLED")

print("\n" + "=" * 60)
print("If any libraries are missing, install them with:")
print("pip install tensorflow keras opencv-python numpy matplotlib pillow")
print("=" * 60)

input("\nPress Enter to exit...")