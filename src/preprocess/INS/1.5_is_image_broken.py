import os
import pandas as pd
from PIL import Image
from tqdm import tqdm
import pickle
from PIL import Image, UnidentifiedImageError

def is_image_broken(path):
    """判断图片是否损坏"""
    try:
        with Image.open(path) as img:
            img.verify()
            img.load()
        return False
    except UnidentifiedImageError:
            # PIL明确无法识别的图片
            return True
    except Exception:
        return False

def clean_broken_images(meta_file_path, image_path):
    df = pd.read_pickle(meta_file_path)
    broken_ids = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_id = row["image_id"]
        user = row["user_name"]
        path = os.path.join(image_path, f"{user}-{img_id}")

        if is_image_broken(path):
            broken_ids.append(img_id)
            print(f"❌ 删除坏图: {path}")

    # 删除坏图对应行
    if broken_ids:
        df = df[~df["image_id"].isin(broken_ids)]
        df.reset_index(drop=True, inplace=True)
        with open(meta_file_path, "wb") as f:
            pickle.dump(df, f)

    print(f"✅ 清理完成，剩余 {len(df)} 条记录")
    return df


if __name__ == "__main__":
    image_path = r"/sda/home/temp/XXXXX/SKAPP-main/datasets/raw_dataset/INSTAGRAM/Images-sample"
    meta_file_path = r"datasets/INS/datasett.pkl"

    clean_broken_images(meta_file_path, image_path)