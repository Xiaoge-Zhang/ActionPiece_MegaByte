import accelerate
from genrec.datasets.AmazonReviews2014.dataset import AmazonReviews2014

cfg = {
    "cache_dir": "cache",
    "category": "Sports_and_Outdoors",
    "split": "leave_one_out",
    "metadata": "sentence",
    "num_proc": 1,
    "accelerator": accelerate.Accelerator(),   # required
}

ds = AmazonReviews2014(cfg)
splits = ds.split()   # required (populates split_data)
print(splits.keys())
print(splits["train"].column_names)
