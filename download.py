import zipfile
import urllib.request
import os

# 1. 下载数据集压缩包 (MovieLens Small)
url = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
zip_path = "ml-latest-small.zip"

if not os.path.exists("ml-latest-small"):
    print("正在下载 MovieLens 数据集...")
    urllib.request.urlretrieve(url, zip_path)
    
    print("解压中...")
    with zipfile.ZipFile(zip_path, 'r') as zip_ref:
        zip_ref.extractall(".")
    print("数据集准备完毕！")
else:
    print("数据集已存在。")