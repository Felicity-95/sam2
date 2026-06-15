import os

# 把这里换成你存放那些 object_76_10020.jpg 图片的实际文件夹路径
folder_path = r"D:\AI_projects\videos\images\object_76\sam_data"

# 获取所有图片文件，并按原名称排序（确保视频帧的先后顺序不会乱）
files = sorted([f for f in os.listdir(folder_path) if f.endswith(('.jpg', '.png', '.jpeg'))])

for i, filename in enumerate(files):
    ext = os.path.splitext(filename)[1]
    # 构建新的纯数字文件名，例如 00000.jpg (保留 5 位占位符)
    new_name = f"{i:05d}{ext}"
    
    old_path = os.path.join(folder_path, filename)
    new_path = os.path.join(folder_path, new_name)
    
    os.rename(old_path, new_path)

print(f"重命名完成！共处理了 {len(files)} 个文件。")