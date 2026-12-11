# Scikit-learn
import os
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from common.model_mixer import MLP_Mixer,MLP_Mixer
from common.utils import train_from_scratch
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import StratifiedKFold
from torchvision import transforms
from common.lora_utils import print_params,get_updated_model
from sklearn.model_selection import train_test_split
from common.model_mixer import TokenMixingMLP, ChannelMixingMLP, OutputMLP

import argparse



def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args():
    parser = argparse.ArgumentParser(description='PyTorch Olivetti Faces unlearning')
    parser.add_argument('--epochs', type=int, default=200, metavar='N',
                        help='number of epochs to train (default: 14)')
    parser.add_argument('--lr', type=float, default=0.01, metavar='LR',
                        help='learning rate (default: 0.1)')

    ## unlearn face id
    parser.add_argument('--unlearn', type=str, default="5",
                        help='unlearning person id')
    parser.add_argument('--unweight', type=float, default=-0.5,
                        help='unlearning person id')

    parser.add_argument('--test_size', type=float, default=0.2,
                        help='validation set size ratio (default: 0.2)')

    parser.add_argument('--model_name', type=str, default="from_scratch_unlearn_mixer",
                        help='unlearning person id')
    parser.add_argument('--save_path', type=str, default=None)
    parser.add_argument('--tsne_save_dir', type=str, default=None)

    parser.add_argument('--unlearn_class', type=int, default=3,
                        help='Unlearn class id, default is 3')

    ## train configurations
    parser.add_argument('--cuda', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=10, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU id')


    args = parser.parse_args()
    return args

options = parse_args()

print(options)

os.environ['CUDA_VISIBLE_DEVICES'] = str(options.gpu_id)
set_seed(options.seed)

# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)
# # Unlearn ID set (example)
unlearn_id_set = [options.unlearn_class]  # Replace with actual unlearn ids
print(f"unlearning people id set is {unlearn_id_set}")

# 定义数据增强变换
data_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(30),
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(64, scale=(0.8, 1.2)),
    transforms.ToTensor()
])

# 数据集加载
X, y = fetch_olivetti_faces(shuffle=True, return_X_y=True)
X, y = X / 1.0, y

# 只选取前10类
selected_classes = list(range(5))
selected_mask = np.isin(y, selected_classes)
X_selected = X[selected_mask]
y_selected = y[selected_mask]

# 将数据集转换为Tensor
X = torch.tensor(X_selected.reshape(-1, 1, 64, 64), dtype=torch.float32)
y = torch.tensor(y_selected, dtype=torch.long)

# 数据增强
augmented_X, augmented_y = [], []

for idx in range(len(X)):
    img = X[idx].numpy().transpose((1, 2, 0))
    label = y[idx].item()
    augmented_X.append(X[idx].numpy())
    augmented_y.append(label)
    for _ in range(29):  # 5次增强，加上原图总共10张
        augmented_img = data_transforms(img).numpy()
        augmented_X.append(augmented_img)
        augmented_y.append(label)

# === 关键修改：创建包含所有数据的数组，然后移除unlearn_id_set中的类别 ===
# 将 augmented_y 列表转换为 PyTorch 张量
augmented_y_tensor = torch.tensor(augmented_y, dtype=torch.long)

# 现在可以安全地使用 .numpy() 方法了
y_all = augmented_y_tensor.numpy()
augmented_X_array = np.array(augmented_X)

# 创建完整的训练集和验证集的划分（包含所有类别）
X_train_full, X_val, y_train_full, y_val = train_test_split(
    augmented_X_array,
    augmented_y_tensor.numpy(),  # 转换为 NumPy 数组用于分层抽样
    test_size=options.test_size,
    random_state=options.seed,
    stratify=augmented_y_tensor.numpy()  # 分层抽样需要数组形式
)

print(f"\n原始数据集大小: {len(augmented_X_array)}")
print(f"原始划分结果:")
print(f"  训练集大小: {len(X_train_full)}")
print(f"  验证集大小: {len(X_val)}")

# 创建掩码：只保留训练集中不在unlearn_id_set中的类别
train_keep_mask = ~np.isin(y_train_full, unlearn_id_set)

# 应用掩码筛选训练数据
X_train = X_train_full[train_keep_mask]
y_train = y_train_full[train_keep_mask]

print(f"\n过滤后的训练集大小: {len(X_train)} (移除了{len(X_train_full) - len(X_train)}个样本)")
print(f"验证集保持原样大小: {len(X_val)} (包含所有类别)")

# 将结果转换回 PyTorch 张量
X_train = torch.tensor(X_train, dtype=torch.float32).reshape(-1, 1, 64, 64)
X_val = torch.tensor(X_val, dtype=torch.float32).reshape(-1, 1, 64, 64)
y_train = torch.tensor(y_train, dtype=torch.long)
y_val = torch.tensor(y_val, dtype=torch.long)

# === 统计信息 ===
# 被移除的样本统计
train_unlearn_mask = np.isin(y_train_full, unlearn_id_set)
train_unlearn_y = y_train_full[train_unlearn_mask]

print(f"\n从训练集中移除的样本统计:")
print(f"总移除样本数: {len(train_unlearn_y)}")
print(f"被移除的类别分布:")
for unlearn_id in unlearn_id_set:
    count = np.sum(train_unlearn_y == unlearn_id)
    print(f"  类别 {unlearn_id}: {count} 个样本")

# 验证集的分布
val_y_np = y_val.numpy()  # 转换为 NumPy 数组进行统计
val_unique, val_counts = np.unique(val_y_np, return_counts=True)
print(f"\n验证集类别分布 (包含所有类别):")
for cls, count in zip(val_unique, val_counts):
    print(f"  类别 {cls}: {count} 个样本")

# 训练集被移除类别后的分布
y_train_np = y_train.numpy()
train_unique, train_counts = np.unique(y_train_np, return_counts=True)
print(f"\n训练集被移除类别后的分布:")
for cls, count in zip(train_unique, train_counts):
    print(f"  类别 {cls}: {count} 个样本")

# === 继续处理数据 ===
print(f"\nFinal dataset sizes:")
print(f"Training set size: {len(X_train)} samples")
print(f"Validation set size: {len(X_val)} samples")

# 数据预处理
X_train_resized = F.interpolate(X_train, size=(16, 16), mode='bilinear', align_corners=False).to(device)
X_val_resized = F.interpolate(X_val, size=(16, 16), mode='bilinear', align_corners=False).to(device)
y_train = y_train.to(device)
y_val = y_val.to(device)



model = MLP_Mixer(
    n_layers    = 2,    # 2         2           6
    n_channel   = 20,   # 20        20          128
    n_hidden    = 32,    # 64        64          128
    n_output    = 6,         # 10        10          100
    image_size  = 16,       # 28        32          32
    patch_size  = 4,  # 2         4           4
    n_image_channel=1 # 1
    ).to(device)
# best_model_state = torch.load("./common/checkpoint/model_mixer.pth")
# model.load_state_dict(best_model_state)


print('train unlearning model')

# 准备用于遗忘学习的模型
print("\nOriginal model parameters:")
print_params(model)


# 训练配置
optimizer = torch.optim.Adam(model.parameters(), lr=options.lr)
loss_function = nn.CrossEntropyLoss()

# 进行遗忘训练
print(f"\nStarting unlearning training for {options.epochs} epochs...")
train_loss, test_loss, train_acc, overall_test_acc, target_test_acc, other_test_acc = train_from_scratch(
    training_features=X_train_resized,
    training_labels=y_train,
    test_features=X_val_resized,
    test_labels=y_val,
    model=model,
    optimizer=optimizer,
    loss_function=loss_function,
    epochs=options.epochs,
    args = options,
    device=device)


# 输出最终性能
print(f"\n{'='*50}")
print(f"Final Training Accuracy: {train_acc[-1]*100:.2f}%")
print(f"Final Validation Accuracy: {overall_test_acc[-1]*100:.2f}%")
print(f"Unlearned classes: {unlearn_id_set}")
print(f"Unlearned accuracy: {target_test_acc[-1]*100:.2f}%")
print(f"Remain accuracy: {other_test_acc[-1]*100:.2f}%")
print('='*50)
