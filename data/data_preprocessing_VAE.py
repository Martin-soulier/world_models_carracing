import numpy as np 
import os
import glob
from PIL import Image
from tqdm import tqdm
from torch.utils.data import Dataset
import torch
import bisect    


def preprocessing_frame_dataVAE(frame, vertical_cut=84):

    """Crop, resize, and convert a raw frame into a uint8 CHW tensor.

    Args:
        frame (np.ndarray): Raw RGB frame of shape `(96, 96, 3)`.
        vertical_cut (int, optional): Vertical crop height before resizing. Defaults to 84.

    Returns:
        torch.Tensor: Preprocessed `uint8` tensor of shape `(3, 64, 64)`.
    """

    frame = frame[:vertical_cut, :,:]
    frame = Image.fromarray(frame, mode="RGB")
    
    frame = frame.resize((64, 64), resample=Image.BILINEAR)

    frame = np.array(frame, dtype=np.uint8)
    tensor_frame = torch.from_numpy(frame).permute(2, 0, 1)
    return tensor_frame

def preprocessing_frame(frame,vertical_cut=84):
    
    """Preprocess a frame and normalize pixel values to `[0.0, 1.0]`"""

    tensor_frame = preprocessing_frame_dataVAE(np.array(frame, dtype=np.uint8),vertical_cut)
    preprocessed_frame = tensor_frame.to(torch.float32) / 255.0
    return preprocessed_frame
    

def preprocessing_dataset_VAE(data_dir, chunk_size=1000,ratio=1,output_dir="/kaggle/working/shard"):

    """Convert `.npz` rollout images into batched `.pt` shard files.

    Args:
        data_dir (str): Root directory containing `.npz` files with an `images` key.
        chunk_size (int, optional): Number of frames per saved shard. Defaults to 1000.
        ratio (int, optional): Subsampling step along each rollout. Defaults to 1.
        output_dir (str, optional): Output folder for `.pt` shards. Defaults to `"/kaggle/working/shard"`.
    """

    files_path = glob.glob(os.path.join(data_dir,"**/*.npz"), recursive=True)

    os.makedirs(output_dir, exist_ok=True)
    current_chunk = []
    chunk_idx = 0 

    print("Starting the conversion : npz into pt")
    for path in tqdm(files_path):
        with np.load(path, allow_pickle=True) as data:
            if "images" in data:
                for rollouts in data["images"]:
                    for img_idx,image in enumerate(rollouts):
                        if img_idx % ratio == 0:
                            processed_img = preprocessing_frame_dataVAE(np.array(image,dtype=np.uint8))
                            current_chunk.append(processed_img)
                            if len(current_chunk) >= chunk_size:
                                chunk_tensor = torch.stack(current_chunk)
                                torch.save(chunk_tensor, os.path.join(output_dir, f"shard_{chunk_idx:05d}.pt"))
                                chunk_idx += 1
                                current_chunk = []

    if len(current_chunk) > 0:
        chunk_tensor = torch.stack(current_chunk)
        torch.save(chunk_tensor, os.path.join(output_dir, f"shard_{chunk_idx}.pt"))
        chunk_idx += 1

    print(f"Conversion finished, {chunk_idx} shard files saved in {output_dir}")

    return None


class KaggleCarRacingDataset(Dataset):

    """PyTorch Dataset indexing preprocessed `.pt` frame shards for VAE training.

    Args:
        data_processed_dir (str): Directory containing `shard_*.pt` tensor files.
    """

    def __init__(self,data_processed_dir):

        self.shard_paths = sorted(glob.glob(os.path.join(data_processed_dir, "shard_*.pt"), recursive=False))
        self.cumulative_sizes = []
        self.total_len = 0

        print("Indexing the shard...")
        for path in tqdm(self.shard_paths):
            tensor = torch.load(path, weights_only=True,mmap=True)
            self.total_len += len(tensor)
            self.cumulative_sizes.append(self.total_len)
            
        print(f"Shards are indexed ! {self.total_len} frames loaded.")

        return None 

    def __len__(self):
        return self.total_len

    def __getitem__(self, idx):
        shard_idx = bisect.bisect_right(self.cumulative_sizes, idx)

        new_idx = idx if shard_idx == 0 else idx - self.cumulative_sizes[shard_idx - 1]
        shard_tensor = torch.load(self.shard_paths[shard_idx], weights_only=True)
        
        frame = shard_tensor[new_idx].to(torch.float32) / 255.0 
        del shard_tensor
        
        return frame