import numpy as np 
import os
import glob
from torchvision import transforms
from PIL import Image
import tqdm
from torch.utils.data import Dataset

def preprocessing_frame(frame, vertical_cut=84):
    frame = frame[:vertical_cut, :,:]
    frame = Image.fromarray(frame, mode="RGB")
    
    frame = frame.resize((64, 64), resample=Image.BILINEAR)
    transform_to_tensor = transforms.ToTensor()
    tensor_frame = transform_to_tensor(frame)
    return tensor_frame


class KaggleCarRacingDataset(Dataset):

    def __init__(self,data_dir):

        files_path = glob.glob(os.path.join(data_dir, "**/*.npz"), recursive=True)
        self.images = []

        print("Start: Loading rollouts from Kaggle...")
        for path in tqdm(files_path):
            data = np.load(path,allow_pickle=True)
            if "images" in data:
                for rollouts in data["images"]:
                    for image in rollouts:
                        if image.shape != (96, 96, 3):
                            print("error", image.shape)
                        self.images.append(image)
            
        self.images = np.array(self.images, dtype=np.uint8)
        print(f"Dataset is ready! {len(self.images)} frames loaded.")

        return None 

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        frame = self.images[idx]
        return preprocessing_frame(frame)