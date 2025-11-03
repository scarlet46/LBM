import os
import shutil
# 请替换为实际的文件路径和目标目录
file_path = "/home/zgzheng/Project/database_download/cellxgene/h5ad-scanpy/normal/check/cellxgene_human_normal.data.list"
target_directory = "/home/zqliu02/code/GPT2Block-pretrain/data/cellxgene"

try:
    with open(file_path, 'r') as file:
        for line in file:
            # 分割每行，获取数字和文件路径
            parts = line.split()
            if len(parts) == 2:
                number, file_path = parts
                # 构建目标路径
                target_path = os.path.join(target_directory, number, os.path.basename(file_path))
                
                # 确保目标子目录存在
                os.makedirs(os.path.dirname(target_path), exist_ok=True)

                # 创建软连接
                os.symlink(file_path, target_path)
                print(f"软连接已创建: {target_path}")

except FileNotFoundError:
    print(f"文件 {file_path} 未找到，请确保路径正确。")
except Exception as e:
    print(f"发生错误: {str(e)}")
