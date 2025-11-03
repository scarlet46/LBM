import os
import argparse
# Define __main__ function.
if __name__ == "__main__":

    # Parse arguments.
    parser = argparse.ArgumentParser(description = "Collect gene expression from single cell dataset and store it into a pickle object.")
    parser.add_argument("--file_path", default = "/home/zgzheng/Project/database_download/final-merge-data/merge2/normal/all.human_normal.data_del_4_dataset.list", type = str)
    parser.add_argument("--target_directory", default = "/home/zqliu02/code/GPT2Block-pretrain/data/cellxgene", type = str)
    args = parser.parse_args()


    try:
        with open(args.file_path, 'r') as file:
            
            for line in file:
                # 分割每行，获取数字和文件路径
                parts = line.split()[0]
                if parts.split('/')[-2] != "":
                    file_part = parts.split('/')[-2]
                else:
                    file_part = parts.split('/')[-3]
                
                    # 构建目标路径
                target_path = os.path.join(args.target_directory,file_part,parts.split('/')[-1])
                
                # 确保目标子目录存在
                os.makedirs(os.path.dirname(target_path), exist_ok=True)

                # 创建软连接
                os.symlink(parts, target_path)
                print(f"软连接已创建: {target_path}")

    except FileNotFoundError:
        print(f"文件 {args.file_path} 未找到，请确保路径正确。")
    except Exception as e:
        print(f"发生错误: {str(e)}")
