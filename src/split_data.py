import os
import shutil
import random

# Set paths
DATA_DIR = 'C:\\Users\\ASUS\\Downloads\\20235822\\CVTraining\\data'
TRAIN_DIR = os.path.join(DATA_DIR, 'train')
VAL_DIR = os.path.join(DATA_DIR, 'val')
ORIG_DIR = 'c:/Users/ASUS/Downloads/20235822/CVTraining/data1'  # Place all original images here, organized by class

# Fraction for train split
TRAIN_FRAC = 0.7

# Create train/val folders if not exist
os.makedirs(TRAIN_DIR, exist_ok=True)
os.makedirs(VAL_DIR, exist_ok=True)

for class_name in os.listdir(ORIG_DIR):
	class_path = os.path.join(ORIG_DIR, class_name)
	if not os.path.isdir(class_path):
		continue
	images = os.listdir(class_path)
	random.shuffle(images)
	split_idx = int(len(images) * TRAIN_FRAC)
	train_images = images[:split_idx]
	val_images = images[split_idx:]

	# Create class folders in train/val
	os.makedirs(os.path.join(TRAIN_DIR, class_name), exist_ok=True)
	os.makedirs(os.path.join(VAL_DIR, class_name), exist_ok=True)

	# Move images
	for img in train_images:
		src = os.path.join(class_path, img)
		dst = os.path.join(TRAIN_DIR, class_name, img)
		shutil.copy2(src, dst)
	for img in val_images:
		src = os.path.join(class_path, img)
		dst = os.path.join(VAL_DIR, class_name, img)
		shutil.copy2(src, dst)
print('Data split complete.')
