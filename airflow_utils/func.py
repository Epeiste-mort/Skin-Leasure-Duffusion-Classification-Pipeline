from torchvision import transforms as T

augment = T.Compose([
    T.RandomHorizontalFlip(),
    T.RandomAffine(
        degrees=20,
        translate=(0.1, 0.1),
        scale=(0.9, 1.1),
        shear=10
    ),
    T.Resize((512, 512)),
    T.ToTensor()
])

transform = T.Compose([
    T.Resize((512, 512)),
    T.ToTensor()
])

to_pil = T.ToPILImage()