from data.flickr8k.dataset import Flickr8kDataset

ds = Flickr8kDataset(split="train")
img, cap = ds[0]

print("Image shape:", img.shape)
print("Caption:", cap)
