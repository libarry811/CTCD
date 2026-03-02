import os

# ================= 配置区域 =================
# 你的 WHUCD 根目录
BASE_DIR = r"D:\DeepLearning\dataset\WHUCD"
# ===========================================

def generate_list(split_name):
    # 我们去 A 文件夹里扫描文件名 (A, B, OUT 里的文件名是一模一样的)
    img_folder = os.path.join(BASE_DIR, f"{split_name}_cropped", "A")
    
    # 我们把 txt 文件统一保存在 WHUCD/list 文件夹下
    list_dir = os.path.join(BASE_DIR, "list")
    os.makedirs(list_dir, exist_ok=True)
    txt_path = os.path.join(list_dir, f"{split_name}.txt")
    
    if not os.path.exists(img_folder):
        print(f"❌ 找不到文件夹: {img_folder}")
        return
        
    # 获取所有的 .png 图片
    files = [f for f in os.listdir(img_folder) if f.endswith('.png')]
    
    # 按照字典序排个序 (保证每次生成的列表顺序固定)
    files.sort()
    
    # 写入 txt 文件
    with open(txt_path, 'w') as f:
        for file_name in files:
            f.write(file_name + '\n')
            
    print(f"✅ 成功生成 {split_name}.txt，共记录了 {len(files)} 张图片！")

if __name__ == '__main__':
    print("📋 开始生成数据集点名册...")
    generate_list('train')
    generate_list('val')
    generate_list('test')
    print(f"\n✨ 全部搞定！列表保存在: {os.path.join(BASE_DIR, 'list')}")
    print("💡 现在你可以去修改 main_cd.py 的路径，开始训练了！")