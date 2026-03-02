import os
import shutil
import random
from tqdm import tqdm

# ================= 配置区域 =================
BASE_DIR = r"D:\DeepLearning\dataset\WHUCD"

# 你刚才跑完生成的三个文件夹
src_dirs = [
    os.path.join(BASE_DIR, "train_cropped"),
    os.path.join(BASE_DIR, "val_cropped"),
    os.path.join(BASE_DIR, "test_cropped")
]

# 严格按照论文新建的终极文件夹
dst_train = os.path.join(BASE_DIR, "train_paper")
dst_val = os.path.join(BASE_DIR, "val_paper")
dst_test = os.path.join(BASE_DIR, "test_paper")
# ===========================================

def match_paper_exact_split():
    print("🔍 阶段一：收集所有 7434 张切片...")
    all_files = []
    
    # 从现有的文件夹中找出所有的图片
    for d in src_dirs:
        a_dir = os.path.join(d, 'A')
        if os.path.exists(a_dir):
            for f in os.listdir(a_dir):
                if f.endswith('.png'):
                    # 记录：(原文件夹路径, 文件名)
                    all_files.append((d, f))
                    
    total_count = len(all_files)
    print(f"   📊 成功收集到总计 {total_count} 张图片。")
    
    if total_count != 7434:
        print(f"❌ 警告：总数量不是 7434（当前为 {total_count}）。请确认你没有误删文件！")
        return

    print("\n🔀 阶段二：全局随机打乱 (洗牌)...")
    random.seed(42) # 固定随机种子，保证每次“随机”的结果一致，方便复现
    random.shuffle(all_files)

    # 严格按照论文数量切分列表
    train_files = all_files[:5947]               # 0 到 5946
    val_files = all_files[5947:5947+743]         # 5947 到 6689
    test_files = all_files[5947+743:]            # 6690 到底 (正好 744 张)

    # 移动文件的核心函数
    def move_files(file_list, target_dir, desc):
        os.makedirs(os.path.join(target_dir, 'A'), exist_ok=True)
        os.makedirs(os.path.join(target_dir, 'B'), exist_ok=True)
        os.makedirs(os.path.join(target_dir, 'OUT'), exist_ok=True)

        for src_base, fname in tqdm(file_list, desc=desc):
            for sub in ['A', 'B', 'OUT']:
                src_path = os.path.join(src_base, sub, fname)
                dst_path = os.path.join(target_dir, sub, fname)
                if os.path.exists(src_path):
                    shutil.move(src_path, dst_path)

    print("\n🚚 阶段三：开始精确分配...")
    move_files(train_files, dst_train, "分配 Train (5947)")
    move_files(val_files, dst_val, "分配 Val (743)")
    move_files(test_files, dst_test, "分配 Test (744)")

    # 清理旧的空文件夹
    for d in src_dirs:
        if os.path.exists(d):
            try:
                shutil.rmtree(d)
            except:
                pass
                
    # 把新文件夹重命名为标准名称 (方便你后续代码读取)
    os.rename(dst_train, os.path.join(BASE_DIR, "train_cropped"))
    os.rename(dst_val, os.path.join(BASE_DIR, "val_cropped"))
    os.rename(dst_test, os.path.join(BASE_DIR, "test_cropped"))

    print("\n" + "="*40)
    print("✨ 完美复刻论文数据集！最终盘点：")
    print("="*40)
    print(f" 📁 训练集 (train_cropped) : {len(os.listdir(os.path.join(BASE_DIR, 'train_cropped', 'A')))} 张")
    print(f" 📁 验证集 (val_cropped)   : {len(os.listdir(os.path.join(BASE_DIR, 'val_cropped', 'A')))} 张")
    print(f" 📁 测试集 (test_cropped)  : {len(os.listdir(os.path.join(BASE_DIR, 'test_cropped', 'A')))} 张")
    print("="*40)

if __name__ == "__main__":
    match_paper_exact_split()