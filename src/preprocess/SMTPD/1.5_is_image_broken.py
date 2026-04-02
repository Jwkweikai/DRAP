import os
import pandas as pd
from PIL import Image
from tqdm import tqdm
import pickle
from PIL import Image, UnidentifiedImageError

from PIL import Image, UnidentifiedImageError

def is_image_broken(path):
    """判断图片是否损坏（True=损坏，False=正常）"""
    try:
        with Image.open(path) as img:
            img.load()  # 尝试完整读取像素数据
        return False  # 没出错 => 图片正常
    except (UnidentifiedImageError, OSError, IOError):
        # 文件不是图片、截断、损坏、读不出来等
        return True


def clean_broken_images(meta_file_path, image_path):
    df = pd.read_pickle(meta_file_path)
    broken_ids = []

    for _, row in tqdm(df.iterrows(), total=len(df)):
        img_id = row["image_id"]
        path = os.path.join(image_path, f"{img_id}.jpg")

        if  is_image_broken(path):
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
    image_path = r"datasets/raw_dataset/SMTPD/img_yt"
    meta_file_path = r"datasets/SMTPD/dataset.pkl"

    clean_broken_images(meta_file_path, image_path)