import pandas as pd
import os
from tqdm import tqdm
from icrawler.builtin import GoogleImageCrawler

df = pd.read_csv("D:/baitap/datn/data/query.csv")
list_name_celeb = df["itemLabel"].dropna().tolist()

output_dir = "D:/baitap/datn/data/images"
os.makedirs(output_dir, exist_ok=True)

for name in tqdm(list_name_celeb, desc="Downloading images"):
    person_dir = os.path.join(output_dir, name.replace(" ", "_"))
    os.makedirs(person_dir, exist_ok=True)

    google_crawler = GoogleImageCrawler(
        storage={"root_dir": person_dir},
        downloader_threads=10  
    )
    
    google_crawler.crawl(
        keyword=name,
        max_num=200,  
        min_size=(200, 200),
        file_idx_offset="auto"
    )

print("Tải ảnh hoàn tất!")
