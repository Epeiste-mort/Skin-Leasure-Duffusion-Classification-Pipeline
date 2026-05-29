from imports import T
import os

augment = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomAffine(
        degrees=20,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1),
        shear=10
    ),
    T.Resize((224, 224)),
    T.ToTensor()
])

transform = T.Compose([
    T.Resize((224, 224)),
    T.ToTensor()
])

to_pil = T.ToPILImage()

def get_files_sorted_by_mtime(directory='.'):
    files = [f for f in os.listdir(directory) if os.path.isfile(os.path.join(directory, f))]
    
    sorted_files = sorted(
        files, 
        key=lambda x: os.path.getmtime(os.path.join(directory, x)),
        reverse=True
    )
    
    return sorted_files