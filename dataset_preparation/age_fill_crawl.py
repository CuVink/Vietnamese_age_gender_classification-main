import os
from tqdm import tqdm
from icrawler.builtin import GoogleImageCrawler

# Danh sách keyword riêng biệt (mỗi phần tử là 1 từ khóa riêng)
# keywords = [
#     # Trẻ em độ tuổi 3–5
#     "trẻ em 3 tuổi",
#     "bé gái 3 tuổi",
#     "bé trai 3 tuổi",
#     "trẻ em 3 tuổi chơi đồ chơi",
#     "trẻ em 3 tuổi ngoài trời",
#     "trẻ em 3 tuổi chân dung",
#     "trẻ em mẫu giáo 3 tuổi",
    
#     "trẻ em 4 tuổi",
#     "bé gái 4 tuổi",
#     "bé trai 4 tuổi",
#     "trẻ em 4 tuổi học tập",
#     "trẻ em 4 tuổi trong lớp học",
#     "trẻ em mẫu giáo 4 tuổi",
    
#     "trẻ em 5 tuổi",
#     "bé gái 5 tuổi",
#     "bé trai 5 tuổi",
#     "trẻ em 5 tuổi đọc sách",
#     "trẻ em 5 tuổi chơi ngoài trời",
#     "trẻ em mẫu giáo 5 tuổi chân dung",

#     # Trẻ em độ tuổi 6–9
#     "trẻ em 6 tuổi",
#     "bé gái 6 tuổi",
#     "bé trai 6 tuổi",
#     "học sinh lớp 1",
#     "trẻ em 6 tuổi học bài",
#     "trẻ em 6 tuổi mặc đồng phục",

#     "trẻ em 7 tuổi",
#     "bé gái 7 tuổi",
#     "bé trai 7 tuổi",
#     "học sinh lớp 2",
#     "trẻ em 7 tuổi chơi thể thao",
#     "trẻ em 7 tuổi trong lớp học",

#     "trẻ em 8 tuổi",
#     "bé gái 8 tuổi",
#     "bé trai 8 tuổi",
#     "học sinh lớp 3",
#     "trẻ em 8 tuổi cười",
#     "trẻ em 8 tuổi chân dung ngoài trời",

#     "trẻ em 9 tuổi",
#     "bé gái 9 tuổi",
#     "bé trai 9 tuổi",
#     "học sinh lớp 4",
#     "trẻ em 9 tuổi đọc sách",
#     "trẻ em 9 tuổi học nhóm",

#     # Ngữ cảnh chung bổ sung
#     "học sinh tiểu học Việt Nam",
#     "trẻ em Việt Nam tiểu học",
#     "trẻ em Việt Nam trong lớp học",
#     "trẻ em tiểu học mặc đồng phục",
#     "chân dung học sinh tiểu học",
#     "trẻ em tiểu học chơi thể thao",
#     "trẻ em tiểu học ở sân trường",
#     "trẻ em tiểu học Việt Nam cười"
# ]

# Danh sách keyword riêng biệt (mỗi phần tử là 1 từ khóa riêng)
keywords = [
    

    # Tuổi 10-12
    "trẻ em 10 tuổi", "bé gái 10 tuổi", "bé trai 10 tuổi", "học sinh lớp 5", "học sinh lớp 5 mặc đồng phục", 
    "chân dung học sinh 10 tuổi", "học sinh 10 tuổi Việt Nam",
    "trẻ em 11 tuổi", "bé gái 11 tuổi", "bé trai 11 tuổi", "học sinh lớp 6", "học sinh lớp 6 trong lớp học", 
    "chân dung học sinh 11 tuổi", "học sinh 11 tuổi Việt Nam",
    "trẻ em 12 tuổi", "bé gái 12 tuổi", "bé trai 12 tuổi", "học sinh lớp 7", "học sinh lớp 7 đọc sách", 
    "học sinh 12 tuổi cười", "chân dung học sinh 12 tuổi Việt Nam",

    # Tuổi 13-15
    "thiếu niên 13 tuổi", "nam sinh 13 tuổi", "nữ sinh 13 tuổi", "học sinh lớp 8", "chân dung học sinh 13 tuổi",
    "thiếu niên 14 tuổi", "nam sinh 14 tuổi", "nữ sinh 14 tuổi", "học sinh lớp 9", "học sinh 14 tuổi mặc đồng phục", 
    "chân dung thiếu niên 14 tuổi",
    "thiếu niên 15 tuổi", "nam sinh 15 tuổi", "nữ sinh 15 tuổi", "học sinh lớp 10", "chân dung học sinh cấp 3", 
    "học sinh 15 tuổi ngoài trời",

    # Tuổi 16-19
    "thiếu niên 16 tuổi", "nam sinh 16 tuổi", "nữ sinh 16 tuổi", "học sinh lớp 11", "học sinh 16 tuổi đang học",
    "thiếu niên 17 tuổi", "nam sinh 17 tuổi", "nữ sinh 17 tuổi", "học sinh lớp 12", "học sinh 17 tuổi trong lớp học", 
    "chân dung học sinh lớp 12",
    "thiếu niên 18 tuổi", "nam sinh 18 tuổi", "nữ sinh 18 tuổi", "sinh viên năm nhất", "tân sinh viên Việt Nam", 
    "chân dung 18 tuổi",
    "thiếu niên 19 tuổi", "nam sinh 19 tuổi", "nữ sinh 19 tuổi", "sinh viên đại học Việt Nam", 
    "19 tuổi chân dung", "sinh viên 19 tuổi mặc áo dài"
]

# Thư mục lưu ảnh
# output_dir = "D:/baitap/datn/data/images_3_9"
output_dir = "D:/baitap/datn/data/images_10_19"

os.makedirs(output_dir, exist_ok=True)

for name in tqdm(keywords, desc="Downloading images"):
    person_dir = os.path.join(output_dir, name.replace(" ", "_"))
    os.makedirs(person_dir, exist_ok=True)

    google_crawler = GoogleImageCrawler(
        storage={"root_dir": person_dir},
        downloader_threads=10  
    )
    
    google_crawler.crawl(
        keyword=name,
        max_num=200,  # hoặc 500, 1000 tùy bạn
        min_size=(480, 480),
        file_idx_offset="auto"
    )

print("Tải ảnh hoàn tất!")
