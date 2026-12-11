# Scikit-learn
from sklearn.datasets import fetch_olivetti_faces
# Python
from sklearn.model_selection import StratifiedKFold
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from common.utils import train
import argparse
import os
from torchvision import transforms
from common.model_mixer import MLP_Mixer
from sklearn.model_selection import train_test_split
from tqdm import tqdm
from common.lora_utils_multi import get_updated_model,print_params,LoRALinear_Attention

from common.model_mixer import TokenMixingMLP, ChannelMixingMLP, OutputMLP
from torchinfo import summary
import pandas as pd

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
    parser.add_argument('--epochs', type=int, default=100, metavar='N',
                        help='number of epochs to train (default: 14)')
    parser.add_argument('--lr', type=float, default=0.01, metavar='LR',
                        help='learning rate (default: 0.1)')

    parser.add_argument('--model_name', type=str, default="mixer", metavar='LR',
                        help='learning rate (default: 0.1)')
    parser.add_argument('--save_path', type=str,
                        default='./checkpoint/model_mixer_rram_lora_head_r4.pth',
                        help='checkpoint path for the best RRAM+LoRA model')
    parser.add_argument('--lora_rank', type=int, default=4,
                        help='rank of the Learn LoRA adapter (default: 4)')
    parser.add_argument('--lora_layers', choices=['head', 'all'], default='head',
                        help='add LoRA to the output head only or all channel/output layers')
    parser.add_argument('--tsne_exclude_classes', type=int, nargs='*', default=[5],
                        help='classes omitted from the Learn t-SNE visualization')
    parser.add_argument('--tsne_save_dir', type=str, default=None,
                        help='output directory for the Learn t-SNE figure')


    ## unlearn face id
    parser.add_argument('--test_size', type=float, default=0.2,
                        help='validation set size ratio (default: 0.2)')

    ## train configurations
    parser.add_argument('--cuda', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=10, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU id')


    args = parser.parse_args()
    if args.lora_rank <= 0:
        parser.error('--lora_rank must be positive')
    return args

options = parse_args()

print(options)


os.environ['CUDA_VISIBLE_DEVICES'] = str(options.gpu_id)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)


set_seed(options.seed)

data_transforms = transforms.Compose([
    transforms.ToPILImage(),
    transforms.RandomRotation(30),
    transforms.RandomHorizontalFlip(),
    transforms.RandomResizedCrop(64, scale=(0.8, 1.2)),
    transforms.ToTensor()
])


# Load and preprocess the dataset
X, y = fetch_olivetti_faces(shuffle=True, return_X_y=True)
X, y = X / 1.0, y

# Select all six classes (0–5)
selected_classes = list(range(6))
selected_mask = np.isin(y, selected_classes)
X_selected = X[selected_mask]
y_selected = y[selected_mask]

# Convert to tensors and reshape to (N, 1, 64, 64)
X = torch.tensor(X_selected.reshape(-1, 1, 64, 64), dtype=torch.float32)
y = torch.tensor(y_selected, dtype=torch.long)

# Debug: Check shapes
print(f"X shape: {X.shape}")
print(f"y shape: {y.shape}")

# Data augmentation
augmented_X, augmented_y = [], []
for idx in range(len(X)):
    img = X[idx].numpy().transpose((1, 2, 0))  # Convert to (H, W, C) for transforms
    label = y[idx].item()
    augmented_X.append(X[idx].numpy())  # Store original image
    augmented_y.append(label)
    for _ in range(29):  # 29 augmentations per image
        augmented_img = data_transforms(img).numpy()
        augmented_X.append(augmented_img)
        augmented_y.append(label)

# Convert augmented data to tensors
augmented_X = torch.tensor(augmented_X, dtype=torch.float32).reshape(-1, 1, 64, 64)
augmented_y = torch.tensor(augmented_y, dtype=torch.long)

# Debug: Check shapes after augmentation
print(f"augmented_X shape: {augmented_X.shape}")
print(f"augmented_y shape: {augmented_y.shape}")

# Create training and validation split
X_train, X_val, y_train, y_val = train_test_split(
    augmented_X,
    augmented_y,
    test_size=options.test_size,
    random_state=options.seed,
    stratify=augmented_y.numpy()
)

# Filter out the sixth class (class 5) from the training set
train_classes = list(range(5))  # Classes 0–4
train_mask = torch.isin(y_train, torch.tensor(train_classes, dtype=torch.long, device=y_train.device))
X_train = X_train[train_mask]
y_train = y_train[train_mask]

# Debug: Check shapes and class distribution
print(f"\nDataset split:")
print(f"Training set size: {len(X_train)} samples (classes 0–4)")
print(f"Validation set size: {len(X_val)} samples (classes 0–5)")
print("Training set class distribution:")
for i in range(6):
    print(f"Class {i}: {(y_train == i).sum().item()} samples")
print("Validation set class distribution:")
for i in range(6):
    print(f"Class {i}: {(y_val == i).sum().item()} samples")

# Data preprocessing (resize to 16x16)
X_train_resized = F.interpolate(X_train, size=(16, 16), mode='bilinear', align_corners=False).to(device)
X_val_resized = F.interpolate(X_val, size=(16, 16), mode='bilinear', align_corners=False).to(device)
y_train = y_train.to(device)
y_val = y_val.to(device)

model = MLP_Mixer(
        n_layers    = 2,
        n_channel   = 20,
        n_hidden    = 32,
        n_output    = 6,
        image_size  = 16,
        patch_size  = 4,
        n_image_channel=1
        ).to(device)

model_path = "./common/checkpoint/model_mixer.pth"

model.load_state_dict(torch.load(model_path, map_location=device))
model = model.to(device)
model.eval()  # 设置为评估模式


for name, _ in model.named_parameters():
    print(name)

print("✅ 模型加载完成")

# ======================
# 2. 定义权重文件路径
# ======================
csv_paths = [
    "./learn/conductances/processed_add_(final-results)-PerPatchMLP.mlp.weight.csv",
    "./learn/conductances/processed_add_(final-results)-MixerStack.0.0.mlp1.weight.csv",
    "./learn/conductances/processed_add_(final-results)-MixerStack.0.0.mlp2.weight.csv",
    "./learn/conductances/processed_add_(final-results)-MixerStack.0.1.mlp3.weight.csv",
    "./learn/conductances/processed_add_(final-results)-MixerStack.0.1.mlp4.weight.csv",
    "./learn/conductances/processed_add_(final-results)-MixerStack.1.0.mlp1.weight.csv",
    "./learn/conductances/processed_add_(final-results)-MixerStack.1.0.mlp2.weight.csv",
    "./learn/conductances/processed_add_(final-results)-MixerStack.1.1.mlp3.weight.csv",
    "./learn/conductances/processed_add_(final-results)-MixerStack.1.1.mlp4.weight.csv",
    "./learn/conductances/processed_add_(final-results)-OutputMLP.out_mlp.weight.csv"
]
# 获取模型权重层名称
weight_layers = []
for name, param in model.named_parameters():
    if 'weight' in name:
        weight_layers.append(name)

print("检测到的权重层:")
for i, name in enumerate(weight_layers):
    print(f"{i+1}. {name}")

# 检查层数量匹配
if len(weight_layers) < len(csv_paths):
    raise ValueError(f"模型只有{len(weight_layers)}个权重层，但需要替换{len(csv_paths)}层")

# ======================
## 权重替换函数
# ======================
def replace_weights(model, csv_paths, weight_layers):
    """用CSV文件中的new weights替换模型权重"""
    state_dict = model.state_dict()

    for i, csv_path in enumerate(tqdm(csv_paths, desc="替换权重")):
        layer_name = weight_layers[i]

        # 读取CSV文件中的新权重
        df = pd.read_csv(csv_path)
        new_weights = df['new weights'].values

        # 转换为张量并恢复原始形状
        original_shape = state_dict[layer_name].shape
        new_weights_tensor = torch.tensor(
            new_weights,
            dtype=state_dict[layer_name].dtype
        ).view(original_shape).to(device)

        # 更新状态字典
        state_dict[layer_name] = new_weights_tensor

    # 加载更新后的权重
    model.load_state_dict(state_dict)
    return model


model_replaced = replace_weights(model, csv_paths, weight_layers)

summary(model_replaced,
        input_size=(1,
                   1,
                   16,
                   16),
        col_names=("input_size", "output_size", "num_params"),
        verbose=1)


# ======================
# load lora
# ======================
token_only = (ChannelMixingMLP, OutputMLP)
target_layers = (['OutputMLP.out_mlp']
                 if options.lora_layers == 'head' else None)

# adapter_net = get_updated_model(model, target_modules=token_only,
#                                 mode="add",  rank=6, device=device)

lora_model = get_updated_model(
    model_replaced,
    target_modules=token_only,
    rank=options.lora_rank,
    alpha=4.0,
    mode="add",
    lora_name="lora1",
    device=device,
    target_layers=target_layers,
)
print("\nUpdated model parameters:")
print_params(lora_model)


for module in lora_model.modules():
    if isinstance(module, LoRALinear_Attention):
        module.set_active_lora("lora1")
        module.set_trainable_lora(["lora1"])

# 打印各参数的梯度状态
print("\nParameter gradient status:")
for name, param in lora_model.named_parameters():
    print(f"{name}: requires_grad={param.requires_grad}")


# 训练配置
optimizer = torch.optim.Adam(lora_model.parameters(), lr=options.lr)
loss_function = nn.CrossEntropyLoss()

train_loss, val_loss, train_acc, val_acc = train(
    training_features=X_train_resized,
    training_labels=y_train,
    test_features=X_val_resized,
    test_labels=y_val,
    model=lora_model,
    optimizer=optimizer,
    loss_function=loss_function,
    epochs=options.epochs,
    args = options,
    device=device)

# train() 会把验证集准确率最高的状态重新加载到 lora_model。
# 同时保存结构元数据，独立量化脚本无需再次读取 RRAM CSV。
save_dir = os.path.dirname(options.save_path)
if save_dir:
    os.makedirs(save_dir, exist_ok=True)
torch.save({
    'model_state_dict': lora_model.state_dict(),
    'model_config': {
        'n_layers': 2,
        'n_channel': 20,
        'n_hidden': 32,
        'n_output': 6,
        'image_size': 16,
        'patch_size': 4,
        'n_image_channel': 1,
    },
    'lora_config': {
        'target_modules': ['ChannelMixingMLP', 'OutputMLP'],
        'target_layers': target_layers,
        'rank': options.lora_rank,
        'alpha': 4.0,
        'mode': 'add',
        'lora_name': 'lora1',
    },
    'training_config': vars(options),
    'best_validation_accuracy': max(val_acc),
}, options.save_path)
print(f"Best RRAM+LoRA checkpoint saved to: {options.save_path}")
