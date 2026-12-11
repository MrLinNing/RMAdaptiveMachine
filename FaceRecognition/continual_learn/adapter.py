import os
import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
from common.model_mixer import MLP_Mixer
from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import train_test_split
from common.model_mixer import TokenMixingMLP, ChannelMixingMLP, OutputMLP
from torchvision import transforms
import random
import argparse
# from lora_utils import print_params,get_updated_model
from common.lora_utils_multi import get_updated_model,print_params,LoRALinear_Attention

from torchinfo import summary
from common.utils import train




def set_seed(seed: int):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False



def parse_args():
    parser = argparse.ArgumentParser(description='Continual Learning with LoRA')
    parser.add_argument('--epochs', type=int, default=200, metavar='N',
                        help='number of epochs to train (default: 20)')
    parser.add_argument('--lr', type=float, default=0.05, metavar='LR',
                        help='learning rate (default: 0.001)')

    ## unlearn face id
    parser.add_argument('--unlearn', type=str, default="2",
                        help='unlearning person id')
    parser.add_argument('--unweight', type=float, default=-0.5,
                        help='unlearning person id')

    parser.add_argument('--test_size', type=float, default=0.2,
                        help='validation set size ratio (default: 0.2)')

    parser.add_argument('--model_name', type=str, default="continual_learn_mixer",
                        help='unlearning person id')
    parser.add_argument('--tsne_save_dir', type=str, default=None,
                        help='output directory for the continual-learning t-SNE figure')
    parser.add_argument('--save_path', type=str, default=None,
                        help='output path for the selected continual-learning checkpoint')
    parser.add_argument('--lora_rank', type=int, default=4,
                        help='rank of the loaded unlearning adapter')
    parser.add_argument('--continual_lora_rank', type=int, default=None,
                        help='rank of the new continual adapter; defaults to --lora_rank')
    parser.add_argument('--lora_layers', choices=['head', 'last_block'], default='head',
                        help='scope used by the loaded unlearning adapter')
    parser.add_argument('--continual_lora_layers', choices=['head', 'last_block', 'all'], default='head',
                        help='scope of the new continual adapter')
    parser.add_argument('--unlearn_checkpoint', type=str,
                        default='./checkpoint/best_lora_unlearn_head_r4_epoch15_model.pth',
                        help='checkpoint containing the frozen lora1 unlearning adapter')
    parser.add_argument('--selection_metric', choices=['overall', 'min_retain'],
                        default='min_retain',
                        help='select checkpoints by overall accuracy or worst retained/new class')
    parser.add_argument('--max_forget_acc', type=float, default=0.05,
                        help='maximum forgotten-class validation accuracy for a feasible checkpoint')
    parser.add_argument('--loss_mode', choices=['cross_entropy', 'worst_class'],
                        default='worst_class',
                        help='standard CE or CE with extra weight on the current worst training class')
    parser.add_argument('--worst_class_weight', type=float, default=1.0,
                        help='weight of the maximum per-class loss in worst_class mode')
    parser.add_argument('--new_class', type=int, default=5,
                        help='new class learned during continual learning')
    parser.add_argument('--distill_weight', type=float, default=1.0,
                        help='logit-MSE weight for preserving old retained classes')
    parser.add_argument('--new_class_weight', type=float, default=1.0,
                        help='cross-entropy weight for the newly learned class')
    parser.add_argument('--logit_compactness_weight', type=float, default=0.0,
                        help='weight for within-class logit variance regularization')
    parser.add_argument('--new_class_compactness_weight', type=float, default=0.0,
                        help='extra within-logit variance weight for the new class')
    parser.add_argument('--train_adapters', choices=['continual', 'both'], default='continual',
                        help='train only lora2 (modular CL) or jointly optimize lora1 and lora2')

    parser.add_argument('--unlearn_class', type=int, default=2,
                        help='Unlearn class id, default is 3')

    ## train configurations
    parser.add_argument('--cuda', type=str, default='cuda:0')
    parser.add_argument('--seed', type=int, default=10, metavar='S',
                        help='random seed (default: 1)')
    parser.add_argument('--gpu_id', type=int, default=0, help='GPU id')


    args = parser.parse_args()
    if args.lora_rank <= 0:
        parser.error('--lora_rank must be positive')
    if args.continual_lora_rank is None:
        args.continual_lora_rank = args.lora_rank
    if args.continual_lora_rank <= 0:
        parser.error('--continual_lora_rank must be positive')
    if args.logit_compactness_weight < 0:
        parser.error('--logit_compactness_weight must be non-negative')
    if args.new_class_compactness_weight < 0:
        parser.error('--new_class_compactness_weight must be non-negative')
    return args

options = parse_args()

print(options)

os.environ['CUDA_VISIBLE_DEVICES'] = str(options.gpu_id)
set_seed(options.seed)
# 设备设置
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(device)

######################################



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
selected_classes = list(range(6))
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


# 定义模型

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


token_only = (ChannelMixingMLP, OutputMLP)
if options.lora_layers == 'last_block':
    unlearn_target_layers = ['MixerStack.1.1.mlp3',
                             'MixerStack.1.1.mlp4',
                             'OutputMLP.out_mlp']
else:
    unlearn_target_layers = ['OutputMLP.out_mlp']
if options.continual_lora_layers == 'all':
    continual_target_layers = ['MixerStack.0.1.mlp3',
                               'MixerStack.0.1.mlp4',
                               'MixerStack.1.1.mlp3',
                               'MixerStack.1.1.mlp4',
                               'OutputMLP.out_mlp']
elif options.continual_lora_layers == 'last_block':
    continual_target_layers = ['MixerStack.1.1.mlp3',
                               'MixerStack.1.1.mlp4',
                               'OutputMLP.out_mlp']
else:
    continual_target_layers = ['OutputMLP.out_mlp']

# adapter_net = get_updated_model(model, target_modules=token_only,
#                                 mode="add",  rank=6, device=device)

lora_model = get_updated_model(
    model,
    target_modules=token_only,
    rank=options.lora_rank,
    alpha=4.0,
    mode="add",
    lora_name="lora1",
    device=device,
    target_layers=unlearn_target_layers,
)
print("\nUpdated model parameters:")
print_params(lora_model)

# Step 3: Load checkpoint (assuming it contains lora1)
checkpoint_path = options.unlearn_checkpoint
if not os.path.isfile(checkpoint_path):
    raise FileNotFoundError(f"Unlearning checkpoint not found: {checkpoint_path}")
checkpoint = torch.load(checkpoint_path, map_location=device)
lora_model.load_state_dict(checkpoint)

for module in lora_model.modules():
    if isinstance(module, LoRALinear_Attention):
        module.set_active_lora("lora1")
        module.set_trainable_lora([])
lora_model.eval()
with torch.no_grad():
    reference_train_logits = lora_model(X_train_resized).detach()


cl_net = get_updated_model(
    lora_model,
    target_modules=token_only,
    rank=options.continual_lora_rank,
    alpha=4.0,
    mode="add",
    lora_name="lora2",
    device=device,
    target_layers=continual_target_layers,
)


for module in cl_net.modules():
    if isinstance(module, LoRALinear_Attention):
        # The head contains lora1+lora2; newly adapted backbone layers contain lora2 only.
        available = list(module.lora_branches.keys())
        module.set_active_loras(available)
        trainable_adapters = ([name for name in available if name == "lora2"] if options.train_adapters == 'continual'
                              else available)
        module.set_trainable_lora(trainable_adapters)

adapted_layers = [name for name, module in cl_net.named_modules()
                  if isinstance(module, LoRALinear_Attention)]
print(f"LoRA layers ({len(adapted_layers)}), unlearn rank={options.lora_rank}, "
      f"continual rank={options.continual_lora_rank}: {adapted_layers}")
print(f"Active adapters: lora1 + lora2; trainable adapters: {trainable_adapters}")
print(f"Checkpoint output: checkpoint/best_{options.model_name}_model.pth")

print("\nUpdated model parameters:")
print_params(cl_net)

optimizer = torch.optim.Adam(
      filter(lambda p: p.requires_grad, cl_net.parameters()),
      lr=options.lr
  )

loss_function = nn.CrossEntropyLoss()


train_loss, val_loss, train_acc, val_acc = train(
    training_features=X_train_resized,
    training_labels=y_train,
    test_features=X_val_resized,
    test_labels=y_val,
    model=cl_net,
    optimizer=optimizer,
    loss_function=loss_function,
    epochs=options.epochs,
    args = options,
    device=device,
    reference_train_logits=reference_train_logits)

# train() restores the best-validation state before returning.
output_checkpoint = options.save_path or f"checkpoint/best_{options.model_name}_model.pth"
os.makedirs(os.path.dirname(os.path.abspath(output_checkpoint)), exist_ok=True)
torch.save(cl_net.state_dict(), output_checkpoint)
print(f"Saved best continual-learning checkpoint to {output_checkpoint}")
