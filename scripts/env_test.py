from datasets import load_dataset
import torch

print("Torch version:", torch.__version__)
print("CUDA available:", torch.cuda.is_available())

ds = load_dataset("jxie/flickr8k", split="train[:1%]")


print("HF dataset loaded:", len(ds))
print(ds[0].keys())
